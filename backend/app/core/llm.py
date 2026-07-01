"""
Thin LLM wrapper. Supports Anthropic Claude, OpenAI, or a dependency-free
extractive fallback ("none") so the retrieval pipeline can be explored
and demoed even without an API key.
"""
from app.config import settings


def _anthropic_complete(prompt: str, system: str = "") -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=settings.ANTHROPIC_MODEL,
        max_tokens=1024,
        system=system or None,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _openai_complete(prompt: str, system: str = "") -> str:
    from openai import OpenAI

    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(model=settings.OPENAI_MODEL, messages=messages)
    return response.choices[0].message.content


def _extractive_fallback(prompt: str, system: str = "") -> str:
    """No API key configured -- return a clearly-labeled stub so the rest
    of the pipeline (retrieval, reranking, trace) is still demonstrable."""
    return (
        "[No LLM API key configured -- showing retrieval-only mode.]\n\n"
        "Set ANTHROPIC_API_KEY or OPENAI_API_KEY in backend/.env and set "
        "LLM_PROVIDER accordingly to enable generated answers. The relevant "
        "passages retrieved for your question are shown in the Sources panel."
    )


def complete(prompt: str, system: str = "") -> str:
    provider = settings.LLM_PROVIDER.lower()
    try:
        if provider == "anthropic" and settings.ANTHROPIC_API_KEY:
            return _anthropic_complete(prompt, system)
        if provider == "openai" and settings.OPENAI_API_KEY:
            return _openai_complete(prompt, system)
    except Exception as exc:  # noqa: BLE001
        return f"[LLM call failed: {exc}]"
    return _extractive_fallback(prompt, system)
