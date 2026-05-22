"""nrchd — Local-first LLM enrichment pipeline for CSV files."""

import json
import os
from pathlib import Path

import streamlit as st
from engine.paths import assets_dir as _assets_dir

st.set_page_config(
    page_title="nrchd",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""<style>
/* Tighten page padding */
.block-container { padding-top: 1rem !important; }
/* Reduce header margins */
h1 { margin-top: 0 !important; margin-bottom: 0.25rem !important; }
h2 { margin-top: 0.5rem !important; margin-bottom: 0.25rem !important; }
h3 { margin-top: 0.4rem !important; margin-bottom: 0.2rem !important; }
/* Thinner dividers */
hr { margin: 0.5rem 0 !important; }
/* Reduce gap between stacked widgets */
div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlock"] { gap: 0.25rem; }
/* Tighten metric cards */
div[data-testid="stMetric"] { padding: 0.4rem 0.6rem !important; }
</style>""", unsafe_allow_html=True)

# Load persisted config into session state on first run
_CONFIG_PATH = Path("outputs/.nrchd_config.json")
if "config_loaded" not in st.session_state:
    if _CONFIG_PATH.exists():
        try:
            cfg = json.loads(_CONFIG_PATH.read_text())
            if "run_kb" in cfg:
                st.session_state["run_kb"] = cfg["run_kb"]
            if "llm_provider" in cfg:
                st.session_state["llm_provider"] = cfg["llm_provider"]
            if "llm_family" in cfg:
                st.session_state["llm_family"] = cfg["llm_family"]
            if "llm_model" in cfg:
                st.session_state["llm_model"] = cfg["llm_model"]
        except Exception:
            pass
    st.session_state["config_loaded"] = True

from tabs import tab_data, tab_analyse, tab_knowledge, tab_task, tab_run, tab_results

TABS = ["Input data", "Clean data", "Add Knowledge", "Configure prompts", "Run", "Results"]

_ENV_PATH = Path(".env")
_KEY_MAP = {
    "ANTHROPIC_API_KEY": ("Claude (Anthropic)", "sk-ant-..."),
    "OPENAI_API_KEY":    ("OpenAI", "sk-..."),
    "GROQ_API_KEY":      ("Groq", "gsk_..."),
    "GEMINI_API_KEY":    ("Google Gemini", "AIza..."),
    "OLLAMA_BASE_URL":   ("Ollama base URL", "http://localhost:11434"),
}


def _read_env() -> dict[str, str]:
    result = {}
    if _ENV_PATH.exists():
        for line in _ENV_PATH.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                result[k.strip()] = v.strip()
    return result


def _write_env(updates: dict[str, str]):
    lines = _ENV_PATH.read_text().splitlines() if _ENV_PATH.exists() else []
    written = set()
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                written.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in written:
            new_lines.append(f"{k}={v}")
    _ENV_PATH.write_text("\n".join(new_lines) + "\n")
    for k, v in updates.items():
        if v:
            os.environ[k] = v


def _is_local_request() -> bool:
    try:
        host = st.context.headers.get("host", "")
        return host.startswith("localhost") or host.startswith("127.0.0.1")
    except Exception:
        return False


def _parse_help_sections() -> list[tuple[str, str]]:
    """Split HELP.md on '## ' headings → list of (title, body) tuples."""
    help_path = _assets_dir() / "HELP.md"
    if not help_path.exists():
        return [("Help", "_HELP.md not found._")]
    raw = help_path.read_text(encoding="utf-8")
    sections = []
    current_title = "Overview"
    current_lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith("## "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))
    return sections


import re as _re
_toc_pattern = _re.compile(r"^(\d+)\.\s+\[(.+?)\]\(#.+?\)$")


@st.dialog("Help", width="large")
def _help_dialog():
    import streamlit.components.v1 as components

    sections = _parse_help_sections()
    names = [title for title, _ in sections]
    total = len(sections)

    idx = max(0, min(st.session_state.get("help_idx", 0), total - 1))

    # on_click callbacks — state is set BEFORE the fragment reruns,
    # so no explicit st.rerun() needed and the dialog stays open.
    def _goto(n):
        st.session_state["help_idx"] = n
        st.session_state["_help_sel"] = names[n]

    def _on_sel_change():
        _goto(names.index(st.session_state["_help_sel"]))

    # ── Left-align TOC buttons ────────────────────────────────────────────
    st.markdown("""<style>
    [data-testid="stDialog"] .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
    }
    [data-testid="stDialog"] .stButton > button *  {
        text-align: left !important;
        justify-content: flex-start !important;
    }
    </style>""", unsafe_allow_html=True)

    # ── Navigation bar ────────────────────────────────────────────────────
    sel_col, top_col, up_col, dn_col, bot_col = st.columns([6, 1, 1, 1, 1])

    if "_help_sel" not in st.session_state:
        st.session_state["_help_sel"] = names[idx]

    sel_col.selectbox(
        "Jump to section", names, key="_help_sel",
        label_visibility="collapsed", on_change=_on_sel_change,
    )

    top_col.button("⏮", help="First section", on_click=_goto, args=(0,))
    up_col.button("↑",  help="Previous",      on_click=_goto, args=(max(0, idx - 1),))
    dn_col.button("↓",  help="Next",           on_click=_goto, args=(min(total - 1, idx + 1),))
    bot_col.button("⏭", help="Last section",  on_click=_goto, args=(total - 1,))

    st.caption(f"Section {idx + 1} of {total}")
    st.divider()

    # ── Section content ───────────────────────────────────────────────────
    title, body = sections[idx]
    st.markdown(f"## {title}")

    if "Table of Contents" in title:
        for line in body.splitlines():
            m = _toc_pattern.match(line.strip())
            if m:
                num, label = int(m.group(1)), m.group(2)
                # sections[0]=Overview, sections[1]=TOC, sections[2]=section 1 → offset +1
                st.button(
                    f"{num}. {label}",
                    key=f"toc_{num}",
                    use_container_width=True,
                    on_click=_goto,
                    args=(num + 1,),
                )
            elif line.strip() and line.strip() != "---":
                st.markdown(line)
    else:
        st.markdown(body)

    # ── Keyboard scroll within dialog (Home/End/PageUp/PageDown/↑/↓) ─────
    components.html("""<script>
    (function() {
        function scroller() {
            for (const el of document.querySelectorAll('[data-testid="stDialog"] *')) {
                const s = window.getComputedStyle(el);
                if ((s.overflowY === 'auto' || s.overflowY === 'scroll')
                        && el.scrollHeight > el.clientHeight) return el;
            }
            return document.querySelector('[data-testid="stDialog"]');
        }
        document.addEventListener('keydown', function(e) {
            const el = scroller(); if (!el) return;
            const pg = el.clientHeight * 0.85;
            if      (e.key === 'Home')     { el.scrollTo({top: 0, behavior:'smooth'}); e.preventDefault(); }
            else if (e.key === 'End')      { el.scrollTo({top: el.scrollHeight, behavior:'smooth'}); e.preventDefault(); }
            else if (e.key === 'PageUp')   { el.scrollBy({top: -pg, behavior:'smooth'}); e.preventDefault(); }
            else if (e.key === 'PageDown') { el.scrollBy({top:  pg, behavior:'smooth'}); e.preventDefault(); }
            else if (e.key === 'ArrowUp')  { el.scrollBy({top: -80, behavior:'smooth'}); }
            else if (e.key === 'ArrowDown'){ el.scrollBy({top:  80, behavior:'smooth'}); }
        });
    })();
    </script>""", height=0)


# ── Title row: title | [⚙️ stacked above ❓] ─────────────────────────────────
title_col, btn_col = st.columns([10, 1])
title_col.title("nrchd (Enriched)")
title_col.caption("LLM enrichment pipeline for CSV files · local-first · resumable · multi-provider")

settings_col = btn_col
help_btn_col = btn_col

with settings_col:
    if _is_local_request():
        with st.popover("🔑", help="Set LLM API keys"):
            st.markdown("**API Keys**")
            current_env = _read_env()
            new_vals = {}
            for env_key, (label, placeholder) in _KEY_MAP.items():
                new_vals[env_key] = st.text_input(
                    label,
                    value=current_env.get(env_key, ""),
                    placeholder=placeholder,
                    type="password" if "KEY" in env_key else "default",
                    key=f"settings_{env_key}",
                )
            if st.button("Save", type="primary", key="settings_save"):
                _write_env({k: v for k, v in new_vals.items() if v != current_env.get(k, "")})
                st.success("Saved to .env")
            st.divider()
            st.markdown("**Key status**")
            from dotenv import load_dotenv
            load_dotenv(override=False)
            for env_key, (label, _) in _KEY_MAP.items():
                val = os.environ.get(env_key, "")
                if env_key == "OLLAMA_BASE_URL":
                    st.caption(f"Ollama URL: `{val or 'not set'}`")
                elif val:
                    st.caption(f"✅ {label}")
                else:
                    st.caption(f"❌ {label} — not set")
    else:
        st.caption("🔑", help="Set LLM API keys (localhost only)")

with help_btn_col:
    if st.button("❓"):
        st.session_state["help_idx"] = 0
        _help_dialog()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(TABS)

with tabs[0]:
    tab_data.render()

with tabs[1]:
    tab_analyse.render()

with tabs[2]:
    tab_knowledge.render()

with tabs[3]:
    tab_task.render()

with tabs[4]:
    tab_run.render()

with tabs[5]:
    tab_results.render()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.nrchd-footer {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background-color: var(--background-color);
    backdrop-filter: blur(6px);
    -webkit-backdrop-filter: blur(6px);
    border-top: 1px solid rgba(128,128,128,0.3);
    padding: 8px 24px;
    font-size: 0.78rem;
    color: var(--text-color);
    display: flex;
    gap: 28px;
    align-items: center;
    z-index: 99999;
    min-height: 36px;
    box-sizing: border-box;
}
.nrchd-footer a {
    color: var(--text-color);
    text-decoration: none;
}
.nrchd-footer a:hover {
    text-decoration: underline;
}
/* Ensure scrollable content stops above the footer */
section[data-testid="stMain"] > div:first-child {
    padding-bottom: 52px !important;
}
</style>
<div class="nrchd-footer">
    <span>🌐 <a href="https://mortalapps.com" target="_blank">Visit Mortalapps.com</a> — AI/ML resources, blogs, and interview prep</span>
    <span>📱 <a href="https://play.google.com/store/apps/details?id=com.aiprep.mcq" target="_blank">Try AI Prep app</a> — master all AI/ML topics with quizzes</span>
</div>
""", unsafe_allow_html=True)
