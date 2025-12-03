import json
import logging
import re
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple

from openai_client import OpenAIService

logger = logging.getLogger(__name__)

class LLMMappingError(Exception):
    """Raised when LLM-based header mapping is required but unavailable or failed."""


def _normalize(text: str) -> str:
    """
    Normalize header/field strings for easier comparison.
    """
    if text is None:
        return ""
    lowered = text.strip().lower()
    # Replace common separators with spaces
    spaced = re.sub(r"[_\-./]+", " ", lowered)
    # Collapse multiple spaces
    collapsed = re.sub(r"\s+", " ", spaced)
    return collapsed


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


def _heuristic_map_headers(
    headers: List[str],
    target_fields: List[str],
    synonyms: Optional[Dict[str, List[str]]] = None,
    min_similarity: float = 0.65,
) -> Dict[str, Optional[str]]:
    """
    Fallback mapping without LLM. Uses simple normalization, synonyms and fuzzy match.
    """
    synonyms = synonyms or {}
    normalized_to_target: Dict[str, str] = { _normalize(f): f for f in target_fields }

    # Expand synonyms
    for canonical, alias_list in synonyms.items():
        for alias in alias_list:
            normalized_to_target.setdefault(_normalize(alias), canonical)

    mapping: Dict[str, Optional[str]] = {}
    for header in headers:
        if header is None:
            mapping[header] = None
            continue
        norm = _normalize(header)
        if norm in normalized_to_target:
            mapping[header] = normalized_to_target[norm]
            continue
        # Fuzzy best match
        best_match: Tuple[float, Optional[str]] = (0.0, None)
        for candidate in target_fields:
            score = _similarity(norm, candidate)
            if score > best_match[0]:
                best_match = (score, candidate)
        mapping[header] = best_match[1] if best_match[0] >= min_similarity else None
    return mapping


def _build_mapping_prompt(
    headers: List[str],
    target_fields: List[str],
    guidelines: Optional[str] = None,
    examples: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build a concise prompt asking the model to return strict JSON mapping.
    """
    lines: List[str] = []
    lines.append("You are mapping spreadsheet column headers to a canonical schema.")
    lines.append("Return ONLY a JSON object mapping each input header to a target field or null if unknown.")
    lines.append("Do not include explanations or extra keys; return strict JSON.")
    if guidelines:
        lines.append("")
        lines.append("Guidelines:")
        lines.append(guidelines.strip())
    if examples:
        try:
            ex_json = json.dumps(examples, ensure_ascii=False)
            lines.append("")
            lines.append("Examples (for reference):")
            lines.append(ex_json)
        except Exception:
            pass
    lines.append("")
    lines.append(f"Headers: {json.dumps(headers, ensure_ascii=False)}")
    lines.append(f"TargetFields: {json.dumps(target_fields, ensure_ascii=False)}")
    lines.append("")
    lines.append("Output format example:")
    lines.append('{"<header1>": "<targetField1>", "<header2>": null}')
    return "\n".join(lines)


def map_headers_to_fields(
    headers: List[str],
    target_fields: List[str],
    *,
    service: Optional[OpenAIService] = None,
    model: Optional[str] = None,
    synonyms: Optional[Dict[str, List[str]]] = None,
    guidelines: Optional[str] = None,
    examples: Optional[Dict[str, Any]] = None,
    require_llm: bool = False,
) -> Dict[str, Optional[str]]:
    """
    Map sheet headers to canonical target fields using OpenAI.
    Falls back to heuristic fuzzy mapping if LLM is unavailable or malfunctions.

    Returns dict: { original_header: mapped_target_field | None }
    If require_llm=True, raises LLMMappingError instead of falling back.
    """
    # Guard clauses
    if not headers:
        return {}
    if not target_fields:
        return {h: None for h in headers}

    # Attempt LLM mapping
    ai_service = service or OpenAIService()
    if ai_service.is_configured():
        prompt = _build_mapping_prompt(headers, target_fields, guidelines, examples)
        raw = ai_service.simple_chat(prompt, model=model)
        try:
            parsed = json.loads(raw)
            # Validate result structure and keys
            if isinstance(parsed, dict):
                result: Dict[str, Optional[str]] = {}
                for h in headers:
                    # Preserve original header keys; unknowns become None
                    v = parsed.get(h)
                    if isinstance(v, str):
                        result[h] = v
                    elif v is None:
                        result[h] = None
                    else:
                        # If model returned something odd, coerce to None
                        result[h] = None
                return result
        except Exception as e:
            logger.warning(f"LLM mapping parse failed; using heuristic. Error: {e}")
            if require_llm:
                raise LLMMappingError("LLM mapping failed to return valid JSON.") from e
    else:
        if require_llm:
            raise LLMMappingError("OpenAI service is not configured.")

    # Fallback heuristic
    if require_llm:
        raise LLMMappingError("LLM mapping required but unavailable; heuristic fallback not allowed.")
    return _heuristic_map_headers(headers, target_fields, synonyms=synonyms)


