"""LLM client wrappers for Claude, OpenAI, Groq, and Ollama."""

import os
import asyncio
from dotenv import load_dotenv

load_dotenv()

# Provider families — stable, never change with model releases
PROVIDER_FAMILIES = ["Anthropic", "OpenAI", "Groq", "Google Gemini", "Ollama"]

# Fallback models shown before the user fetches live list
DEFAULT_MODELS: dict[str, list[str]] = {
    "Anthropic":     ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-7"],
    "OpenAI":        ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
    "Groq":          ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
    "Google Gemini": ["gemini-2.0-flash", "gemini-1.5-pro", "gemini-1.5-flash"],
    "Ollama":        ["llama3", "llama3.2:3b", "phi3:mini", "mistral"],
}


def list_models(family: str) -> list[str]:
    """Fetch available models from the provider synchronously. Returns sorted list."""
    try:
        if family == "Anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
            models = client.models.list()
            return sorted([m.id for m in models.data if "claude" in m.id.lower()])

        elif family == "OpenAI":
            import openai
            client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
            models = client.models.list()
            chat_prefixes = ("gpt-", "o1", "o3", "o4")
            exclude = ("instruct", "realtime", "audio", "search")
            ids = [
                m.id for m in models.data
                if any(m.id.startswith(p) for p in chat_prefixes)
                and not any(x in m.id for x in exclude)
            ]
            return sorted(ids, reverse=True)

        elif family == "Groq":
            import groq
            client = groq.Groq(api_key=os.getenv("GROQ_API_KEY", ""))
            models = client.models.list()
            return sorted([m.id for m in models.data], reverse=True)

        elif family == "Google Gemini":
            import google.genai as genai
            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", ""))
            models = client.models.list()
            return sorted([
                m.name.replace("models/", "") for m in models
                if "generateContent" in (m.supported_actions or [])
                and "gemini" in m.name
            ], reverse=True)

        elif family == "Ollama":
            import httpx
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            resp = httpx.get(f"{base}/api/tags", timeout=5)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]

    except Exception:
        pass

    return DEFAULT_MODELS.get(family, [])


class LLMClient:
    """Unified async LLM client."""

    # Keep for any legacy references
    PROVIDERS = PROVIDER_FAMILIES

    def __init__(self, family: str, model: str | None = None):
        self.family = family
        # Accept old-style combined names for backwards compat
        if family not in PROVIDER_FAMILIES:
            family, model = _legacy_split(family)
            self.family = family
        self.model = model or DEFAULT_MODELS.get(self.family, [""])[0]
        self._client = None

    def _get_client(self):
        if self._client:
            return self._client
        if self.family == "Anthropic":
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif self.family == "OpenAI":
            import openai
            self._client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.family == "Groq":
            import groq
            self._client = groq.AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        elif self.family == "Google Gemini":
            import google.genai as genai
            self._client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", ""))
        elif self.family == "Ollama":
            import openai
            self._client = openai.AsyncOpenAI(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama",
            )
        return self._client

    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        client = self._get_client()
        if self.family == "Anthropic":
            msg = await client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system or "You are a helpful assistant.",
                messages=[{"role": "user", "content": prompt}],
            )
            if not msg.content:
                raise ValueError(f"Empty response from {self.family} (no content blocks)")
            text = msg.content[0].text
            if text is None:
                raise ValueError(f"Null text in response from {self.family}")
            return text
        elif self.family == "Google Gemini":
            import google.genai.types as _types
            config = _types.GenerateContentConfig(
                system_instruction=system or None,
                max_output_tokens=max_tokens,
                temperature=temperature,
            )
            resp = await client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            if not resp.text:
                raise ValueError("Empty response from Google Gemini")
            return resp.text
        else:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if not resp.choices:
                raise ValueError(f"Empty response from {self.family} (no choices)")
            content = resp.choices[0].message.content
            if content is None:
                raise ValueError(f"Null content in response from {self.family}")
            return content

    def validate_key(self) -> tuple[bool, str]:
        key_map = {
            "Anthropic":     "ANTHROPIC_API_KEY",
            "OpenAI":        "OPENAI_API_KEY",
            "Groq":          "GROQ_API_KEY",
            "Google Gemini": "GEMINI_API_KEY",
            "Ollama":        None,
        }
        key = key_map.get(self.family)
        if key is None:
            return True, ""
        val = os.getenv(key, "")
        if not val:
            return False, f"{key} is not set in your .env file"
        return True, ""


def _legacy_split(old_provider: str) -> tuple[str, str]:
    """Map old combined provider strings to (family, model)."""
    mapping = {
        "Claude (Haiku)":     ("Anthropic", "claude-haiku-4-5-20251001"),
        "Claude (Sonnet)":    ("Anthropic", "claude-sonnet-4-6"),
        "GPT-4o-mini":        ("OpenAI",    "gpt-4o-mini"),
        "Groq Llama 3.3 70B": ("Groq",      "llama-3.3-70b-versatile"),
        "Groq Llama 3.1 70B": ("Groq",      "llama-3.3-70b-versatile"),
        "Ollama":             ("Ollama",     "llama3"),
    }
    return mapping.get(old_provider, ("Anthropic", "claude-haiku-4-5-20251001"))
