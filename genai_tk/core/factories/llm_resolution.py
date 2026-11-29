"""Model resolution, alias parsing, reasoning effort extraction, and routing helpers.

Provides fuzzy matching against the models.dev database and extracts inline
configuration (e.g. reasoning effort, provider routing) from unified model identifiers.
"""

from __future__ import annotations

import difflib
import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from genai_tk.core.models_db import ModelEntry, get_models_db
from genai_tk.core.providers import PROVIDER_INFO

if TYPE_CHECKING:
    pass

REASONING_EFFORT_PATTERN = re.compile(r"^(?P<alias>.+?)\s*\((?P<effort>[A-Za-z0-9_-]+)\)\s*$")
REASONING_EFFORT_VALUES = {"low", "medium", "high", "minimal", "xhigh", "max", "none"}
REASONING_DISABLE_VALUE = "none"


def _normalize(s: str) -> str:
    """Strip non-alphanumeric characters and lowercase for fuzzy comparison."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _fuzzy_match(query: str, candidates: list[str], n: int = 5, cutoff: float = 0.35) -> list[tuple[str, float]]:
    """Return top-n (candidate, score) pairs sorted by descending similarity score."""
    norm_query = _normalize(query)
    scored: list[tuple[str, float]] = []
    for c in candidates:
        score = difflib.SequenceMatcher(None, norm_query, _normalize(c)).ratio()
        if score >= cutoff:
            scored.append((c, score))
    scored.sort(key=lambda x: -x[1])
    return scored[:n]


def _edenai_fuzzy_match(
    query: str, candidates: list[str], n: int | None = None, cutoff: float = 0.35
) -> list[tuple[str, float]]:
    """Rank EdenAI backends for the same model before neighboring model versions."""
    max_results = n or len(candidates)
    query_normalized = _normalize(query)
    backend_names = sorted(
        {_normalize(candidate.partition("/")[0]) for candidate in candidates},
        key=len,
        reverse=True,
    )
    selected_backend = next(
        (backend for backend in backend_names if query_normalized.endswith(backend) and query_normalized != backend),
        None,
    )
    model_query = query_normalized[: -len(selected_backend)] if selected_backend else query_normalized
    exact_match = next((candidate for candidate in candidates if _normalize(candidate) == query_normalized), None)
    if exact_match is not None:
        selected_model_name, best_base_score = exact_match, 1.0
    else:
        base_scores = [
            (candidate, difflib.SequenceMatcher(None, model_query, _normalize(candidate.rsplit("/", 1)[-1])).ratio())
            for candidate in candidates
        ]
        selected_model_name, best_base_score = max(base_scores, key=lambda match: match[1], default=("", 0.0))
        if best_base_score < cutoff:
            return []

    selected_base = _normalize(selected_model_name.rsplit("/", 1)[-1])
    same_model = [candidate for candidate in candidates if _normalize(candidate.rsplit("/", 1)[-1]) == selected_base]
    same_model_scores = [
        (candidate, difflib.SequenceMatcher(None, query_normalized, _normalize(candidate)).ratio())
        for candidate in same_model
    ]
    same_model_scores.sort(key=lambda match: -match[1])
    if selected_backend:
        requested_backend = [
            match for match in same_model_scores if _normalize(match[0].partition("/")[0]) == selected_backend
        ]
        requested_backend = [(candidate, max(score, best_base_score)) for candidate, score in requested_backend]
        requested_backend_ids = {candidate for candidate, _score in requested_backend}
        same_model_scores = requested_backend + [
            match for match in same_model_scores if match[0] not in requested_backend_ids
        ]
    other_models = [
        (
            candidate,
            max(
                difflib.SequenceMatcher(None, query_normalized, _normalize(candidate)).ratio(),
                difflib.SequenceMatcher(None, selected_base, _normalize(candidate.rsplit("/", 1)[-1])).ratio(),
            ),
        )
        for candidate in candidates
        if candidate not in same_model
    ]
    other_models = [match for match in other_models if match[1] >= cutoff]
    other_models.sort(key=lambda match: -match[1])
    return (same_model_scores + other_models)[:max_results]


def _get_active_models_db() -> Any:
    """Return active models db, honoring patches on llm_factory.get_models_db if present."""
    import sys

    factory_mod = sys.modules.get("genai_tk.core.factories.llm_factory")
    if factory_mod and hasattr(factory_mod, "get_models_db"):
        return factory_mod.get_models_db()
    return get_models_db()


def resolve_model(compact_alias: str, provider_id: str) -> tuple[str, ModelEntry | None, list[tuple[str, float]]]:
    """Fuzzy-resolve a compact alias to a canonical model name using the models.dev database.

    For direct providers (e.g. openai, anthropic) searches that provider's model list.
    For gateway providers (e.g. openrouter, github) searches openrouter's model catalogue
    which contains vendor-prefixed names like ``openai/gpt-4.1-mini``.

    Args:
        compact_alias: User-supplied alias (e.g. ``haiku45``, ``gpt41mini``).
        provider_id: Provider key from PROVIDER_INFO (e.g. ``anthropic``, ``openrouter``).

    Returns:
        Tuple of (canonical_model_name, entry_or_none, top_matches_with_scores).
    """
    db = _get_active_models_db()
    provider_info = PROVIDER_INFO.get(provider_id)
    lookup_provider = "edenai" if provider_id == "edenai-eur" else provider_id
    models = db.provider_models(lookup_provider)

    if not models and provider_info and provider_info.gateway:
        models = db.provider_models("openrouter")

    if not models and provider_info:
        models = {k: v for k, v in db.provider_models("openrouter").items() if k.startswith(f"{lookup_provider}/")}

    if not models:
        if not provider_info:
            raise ValueError(f"Unknown provider '{provider_id}'.")
        raise ValueError(
            f"Provider '{provider_id}' has no entries in the models.dev database. "
            "Add the model explicitly to llm.yaml as an exception."
        )

    candidates = list(models.keys())
    matcher = _edenai_fuzzy_match if lookup_provider == "edenai" else _fuzzy_match
    matches = (
        matcher(compact_alias, candidates, n=len(candidates))
        if matcher is _edenai_fuzzy_match
        else matcher(compact_alias, candidates)
    )
    if matches:
        best_name, _ = matches[0]
        return best_name, models.get(best_name), matches

    top3 = [c for c, _ in matcher(compact_alias, candidates, n=3, cutoff=0)][:3]
    raise ValueError(f"No model matching '{compact_alias}' for provider '{provider_id}'. Closest: {top3}")


def lookup_model_entry(model_name: str, provider: str) -> ModelEntry | None:
    """Look up a model entry from the local models.dev database.

    Supports direct providers (openai, anthropic, mistralai, groq, google) and gateway
    providers (openrouter, github, litellm) that use vendor-prefixed model names such as
    ``openai/gpt-4.1-mini`` or ``anthropic/claude-sonnet-4-5``.
    """
    return _get_active_models_db().lookup(provider, model_name)


# Backward-compatible alias
lookup_lc_profile = lookup_model_entry


def profile_to_capabilities(entry: ModelEntry) -> list[str]:
    """Return the capabilities list for a ``ModelEntry``."""
    return entry.capabilities


def _is_litellm(text: str) -> bool:
    """Validate if a text matches the pattern with 1-2 slashes and length requirements."""
    pattern = r"^([a-zA-Z0-9_.-]{6,}/){1,2}[a-zA-Z0-9_.-]{11,}$"
    return bool(re.match(pattern, text))


def _split_inline_reasoning_effort(llm: str) -> tuple[str, str | None]:
    """Extract inline reasoning effort from an LLM identifier.

    Supported forms include:
    - ``model (high)@provider``
    - ``model(high)@provider``
    - ``model @provider`` (no effort, passthrough)
    """
    if "@" not in llm:
        return llm, None
    model_part, _, provider_part = llm.rpartition("@")
    if not model_part:
        return llm, None
    match = REASONING_EFFORT_PATTERN.match(model_part.strip())
    if not match:
        return llm, None
    alias = match.group("alias").strip()
    effort = match.group("effort").strip()
    if not alias:
        return llm, None
    return f"{alias}@{provider_part}", effort


def _extract_reasoning_settings(
    llm: str,
    llm_params: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Normalize reasoning settings from inline llm syntax and kwargs."""
    resolved_llm, inline_effort = _split_inline_reasoning_effort(llm)
    params = llm_params.copy()

    reasoning_value = params.pop("reasoning", None)
    reasoning_payload: dict[str, Any] = {}
    if isinstance(reasoning_value, dict):
        for key in ("effort", "resume", "max_tokens"):
            value = reasoning_value.get(key)
            if value is not None:
                reasoning_payload[key] = value
    elif reasoning_value is not None:
        logger.warning(
            f"Ignoring invalid 'reasoning' value for '{resolved_llm}': expected dict, got {type(reasoning_value).__name__}."
        )

    legacy_map = {
        "reasoning_effort": "effort",
        "reasoning_resume": "resume",
        "reasoning_max_tokens": "max_tokens",
    }
    for flat_key, nested_key in legacy_map.items():
        value = params.pop(flat_key, None)
        if value is not None and nested_key not in reasoning_payload:
            reasoning_payload[nested_key] = value

    if inline_effort and "effort" not in reasoning_payload:
        reasoning_payload["effort"] = inline_effort

    effort = reasoning_payload.get("effort")
    if isinstance(effort, str):
        normalized_effort = effort.strip().lower()
        if normalized_effort not in REASONING_EFFORT_VALUES:
            raise ValueError(
                f"Invalid reasoning effort '{effort}' for '{resolved_llm}'. "
                f"Valid values: {', '.join(sorted(REASONING_EFFORT_VALUES))}. "
                f"Use '{REASONING_DISABLE_VALUE}' to disable reasoning."
            )
        reasoning_payload["effort"] = normalized_effort

    return resolved_llm, params, (reasoning_payload or None)


def _split_inline_routing(llm: str) -> tuple[str, str | None]:
    """Extract inline provider routing from an LLM identifier.

    Supported forms include:
    - ``model@provider:routing`` (e.g. ``glm5.3fast(low)@openrouter:speed``)
    - ``model@provider`` (no routing, passthrough)
    - ``tag:routing`` (e.g. ``fast_model:speed``)
    """
    if not llm:
        return llm, None

    if "@" in llm:
        model_part, _, provider_part = llm.rpartition("@")
        if ":" in provider_part:
            provider_name, _, routing = provider_part.partition(":")
            provider_name = provider_name.strip()
            routing = routing.strip()
            if provider_name and routing:
                return f"{model_part}@{provider_name}", routing
        return llm, None

    if ":" in llm:
        tag_part, _, routing = llm.partition(":")
        tag_part = tag_part.strip()
        routing = routing.strip()
        if tag_part and routing:
            return tag_part, routing

    return llm, None


def _extract_routing_settings(
    llm: str,
    explicit_routing: str | dict[str, Any] | None,
    llm_params: dict[str, Any],
) -> tuple[str, dict[str, Any], str | dict[str, Any] | None]:
    """Normalize provider routing settings from inline syntax, explicit parameters, and kwargs."""
    resolved_llm, inline_routing = _split_inline_routing(llm)
    params = llm_params.copy()

    routing_kwarg = params.pop("routing", None)
    provider_routing_kwarg = params.pop("provider_routing", None)

    routing_value = explicit_routing or routing_kwarg or provider_routing_kwarg or inline_routing

    return resolved_llm, params, routing_value
