"""Tab 4 — Task: prompt editor, schema builder, test-on-3-rows."""

import asyncio
import json
import streamlit as st
import pandas as pd
from pathlib import Path
from engine.paths import assets_dir as _assets_dir, data_dir as _data_dir


SYSTEM_PROMPT_DEFAULT = (
    "You are a precise data enrichment assistant. "
    "For each row in the input JSON array, return a JSON array of objects with the exact fields specified. "
    "Return only valid JSON — no markdown, no explanation."
)

PROMPT_TEMPLATE_DEFAULT = """\
Analyse each row and return a JSON array with one object per row.

Required fields per object:
{schema_hint}

Input rows:
{rows}
"""


def _build_schema_hint(schema: dict[str, dict]) -> str:
    lines = []
    for field, meta in schema.items():
        lines.append(f'- "{field}" ({meta["type"]}): {meta["description"]}')
    return "\n".join(lines)


def _load_template(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def render():
    st.header("Configure prompts")
    st.caption("Define what the LLM should do with each row.")

    templates_dir = _assets_dir() / "templates"
    samples_dir = _assets_dir() / "samples"
    custom_templates_dir = _data_dir() / "templates"
    custom_templates_dir.mkdir(exist_ok=True)

    BUILTIN_STEMS = {
        "sentiment_analyser", "support_ticket_triage", "question_validator",
        "content_moderation", "lead_scoring", "job_posting_parser",
        "product_catalog_tagger", "news_article_classifier",
        "email_intent_classifier", "survey_response_coder",
    }

    def _split_templates():
        builtin = sorted(templates_dir.glob("*.json")) if templates_dir.exists() else []
        custom = sorted(custom_templates_dir.glob("*.json")) if custom_templates_dir.exists() else []
        return builtin, custom

    # ── Load from template ────────────────────────────────────────────────
    col_load, col_save = st.columns(2)

    with col_load:
        with st.expander("📋 Load from template"):
            builtin_files, custom_files = _split_templates()

            options = {"(none)": None}
            for f in builtin_files:
                try:
                    t = _load_template(f)
                    options[f"⚙️ {t.get('name', f.stem)}"] = f
                except Exception:
                    pass
            for f in custom_files:
                try:
                    t = _load_template(f)
                    options[f"👤 {t.get('name', f.stem)}"] = f
                except Exception:
                    pass

            selected_label = st.selectbox("Template", list(options.keys()), key="_tmpl_select")
            selected_file = options[selected_label]

            if selected_file is not None:
                tmpl = _load_template(selected_file)
                st.caption(tmpl.get("description", ""))

                rec_model = tmpl.get("settings", {}).get("recommended_model", "")
                if rec_model:
                    st.caption(f"Recommended model: **{rec_model}**")

                # Sample CSV download
                sample_path = samples_dir / f"{selected_file.stem}.csv"
                if sample_path.exists():
                    st.download_button(
                        "⬇️ Download sample input CSV",
                        data=sample_path.read_bytes(),
                        file_name=sample_path.name,
                        mime="text/csv",
                        key="_tmpl_sample_dl",
                    )

                if st.button("Apply template", type="primary", key="_tmpl_apply"):
                    st.session_state["task_system"] = tmpl.get("system", SYSTEM_PROMPT_DEFAULT)
                    st.session_state["task_prompt"] = tmpl.get("prompt", PROMPT_TEMPLATE_DEFAULT)
                    st.session_state["task_schema"] = tmpl.get("schema", {})
                    st.session_state["_tmpl_applied"] = tmpl.get("name", selected_file.stem)
                    st.rerun()

            if st.session_state.get("_tmpl_applied"):
                st.success(f"✅ Template **{st.session_state.pop('_tmpl_applied')}** applied — schema, prompt, and system prompt updated below.")

    with col_save:
        with st.expander("💾 Save as template"):
            save_name = st.text_input("Template name", placeholder="e.g. my-classifier")
            if st.button("Save template", disabled=not save_name.strip(), key="_tmpl_save"):
                custom_templates_dir.mkdir(exist_ok=True)
                safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in save_name.strip())
                save_path = custom_templates_dir / f"{safe_stem}.json"
                payload = {
                    "name": save_name.strip(),
                    "system": st.session_state.get("task_system", SYSTEM_PROMPT_DEFAULT),
                    "prompt": st.session_state.get("task_prompt", PROMPT_TEMPLATE_DEFAULT),
                    "schema": st.session_state.get("task_schema", {}),
                }
                save_path.write_text(json.dumps(payload, indent=2))
                st.success(f"Saved to `templates/{safe_stem}.json`")

    st.divider()

    # ── System prompt ─────────────────────────────────────────────────────
    st.subheader("System Prompt")
    if "task_system" not in st.session_state:
        st.session_state["task_system"] = SYSTEM_PROMPT_DEFAULT
    st.text_area(
        "System prompt",
        height=100,
        key="task_system",
        label_visibility="collapsed"
    )

    st.divider()

    # ── Output schema ─────────────────────────────────────────────────────
    st.subheader("Output Schema")
    st.caption("Define the fields the LLM should return for each row.")

    schema: dict = st.session_state.get("task_schema", {})

    with st.form("schema_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([3, 2, 5])
        new_field = c1.text_input("Field name", placeholder="e.g. is_valid")
        new_type  = c2.selectbox("Type", ["bool", "string", "int", "float"])
        new_desc  = c3.text_input("Description", placeholder="e.g. whether the question is well-formed")
        if st.form_submit_button("Add field"):
            if new_field:
                schema[new_field] = {"type": new_type, "description": new_desc}
                st.session_state["task_schema"] = schema

    if schema:
        rows = [{"field": k, "type": v["type"], "description": v["description"]} for k, v in schema.items()]
        edited = st.data_editor(pd.DataFrame(rows), use_container_width=True, num_rows="dynamic", key="schema_editor")
        # Sync edits back
        new_schema = {}
        for _, row in edited.iterrows():
            if pd.notna(row.get("field")) and str(row["field"]).strip():
                new_schema[str(row["field"])] = {"type": row.get("type", "string"), "description": row.get("description", "")}
        st.session_state["task_schema"] = new_schema
        schema = new_schema

    st.divider()

    # ── Prompt template ───────────────────────────────────────────────────
    st.subheader("Prompt Template")
    st.markdown(
        "The prompt template is the **instruction you send to the LLM for every batch of rows**. "
        "Think of it as a reusable brief: you write it once, and nrchd fills in `{rows}` with "
        "the actual data before each API call. The quality of your output depends entirely on "
        "how clearly you instruct the LLM here — what to read, what to produce, and what rules to follow."
    )

    # ── Optional prompt wizard ────────────────────────────────────────────
    _wdf = st.session_state.get("filtered_df")
    df_for_wizard: pd.DataFrame | None = _wdf if _wdf is not None else st.session_state.get("df")
    csv_cols = [c for c in (df_for_wizard.columns.tolist() if df_for_wizard is not None else [])
                if c != "_nrchd_id"]
    kb_selected = st.session_state.get("run_kb", "(none)")

    with st.expander("✨ Build prompt with wizard (optional)"):
        st.caption("Answer 4 questions — nrchd assembles a complete, valid prompt and writes it into the box below. You can edit it afterwards.")

        w_action = st.selectbox(
            "1 · What should the LLM do?",
            ["classify", "extract", "summarise", "score", "validate", "rewrite", "detect", "tag", "translate", "generate"],
            key="_wiz_action",
        )

        w_cols = st.multiselect(
            "2 · Which columns should it read?",
            options=csv_cols,
            default=csv_cols[:2] if len(csv_cols) >= 2 else csv_cols,
            key="_wiz_cols",
            help="Select the columns that contain the data the LLM needs to reason about.",
        ) if csv_cols else st.multiselect("2 · Which columns should it read?", [], key="_wiz_cols",
                                          help="Upload a CSV in the Input data tab first to see columns.")

        w_goal = st.text_input(
            "3 · Describe the goal in one sentence",
            placeholder=f'e.g. "identify the trade sector and flag raw materials"',
            key="_wiz_goal",
        )

        # Per-field constraints pulled from schema
        w_constraints: dict[str, str] = {}
        if schema:
            st.markdown("**4 · Field constraints** *(optional — leave blank for free-form output)*")
            for field, meta in schema.items():
                ftype = meta["type"]
                if ftype == "bool":
                    pass  # no constraint needed
                elif ftype in ("int", "float"):
                    w_constraints[field] = st.text_input(
                        f"`{field}` ({ftype}) — range or rule",
                        placeholder='e.g. "0 to 100" or "1 to 5 stars"',
                        key=f"_wiz_c_{field}",
                    )
                else:
                    w_constraints[field] = st.text_input(
                        f"`{field}` (string) — allowed values",
                        placeholder='e.g. "Agriculture, Manufacturing, Energy" or leave blank',
                        key=f"_wiz_c_{field}",
                    )

        w_col1, w_col2 = st.columns(2)
        w_uncertain = w_col1.selectbox(
            "When the LLM is unsure",
            ["return null", "return best guess", 'return "unknown"'],
            key="_wiz_uncertain",
        )
        w_tone = w_col2.selectbox(
            "Tone",
            ["Concise", "Detailed", "Formal", "Analytical", "Empathetic"],
            key="_wiz_tone",
        )

        if st.button("Generate prompt", type="primary", key="_wiz_generate"):
            col_list = ", ".join(f"`{c}`" for c in w_cols) if w_cols else "each row"
            goal_part = f" to {w_goal.strip()}" if w_goal.strip() else ""

            lines = []

            if kb_selected and kb_selected != "(none)":
                lines += [
                    "Use the following reference material to inform your answers:",
                    "{context}",
                    "",
                ]

            lines += [
                f"For each row, {w_action} the {col_list} column(s){goal_part}.",
                "",
            ]

            constraint_lines = []
            for field, rule in w_constraints.items():
                if rule and rule.strip():
                    ftype = schema[field]["type"]
                    if ftype in ("int", "float"):
                        constraint_lines.append(f'- `{field}`: {rule.strip()}')
                    else:
                        constraint_lines.append(f'- `{field}`: must be one of — {rule.strip()}')
            if constraint_lines:
                lines += ["Field constraints:"] + constraint_lines + [""]

            uncertain_map = {
                "return null": "return null for that field",
                "return best guess": "return your best guess",
                'return "unknown"': 'return "unknown"',
            }
            lines.append(f"If the input is missing or ambiguous, {uncertain_map[w_uncertain]}.")
            lines.append(f"Be {w_tone.lower()}.")
            lines.append("")

            if schema:
                field_list = ", ".join(
                    f'{k} ({v["type"]})' for k, v in schema.items()
                )
                lines.append(f"Return ONLY a valid JSON array — one object per row — with these exact fields: {field_list}.")
            else:
                lines.append("Return ONLY a valid JSON array with one object per row.")

            lines += ["", "Input rows:", "{rows}"]

            generated = "\n".join(lines)
            st.session_state["task_prompt"] = generated
            st.success("Prompt generated — see the text area below. Edit freely.")

    schema_hint = _build_schema_hint(schema) if schema else "(define schema above)"
    default_prompt = PROMPT_TEMPLATE_DEFAULT.replace("{schema_hint}", schema_hint)

    if "task_prompt" not in st.session_state:
        st.session_state["task_prompt"] = default_prompt

    st.text_area(
        "Prompt template",
        height=250,
        key="task_prompt",
        label_visibility="collapsed"
    )

    st.divider()


