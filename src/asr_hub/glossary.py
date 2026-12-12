"""Glossary / hotwords parsing, post-ASR replacement, and prompt helpers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ParsedGlossary:
    """Parsed glossary containing explicit replacement rules and plain terms."""

    replacements: list[tuple[str, str]] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)

    @property
    def prompt_terms(self) -> list[str]:
        """All canonical terms (plain terms + replacement targets), deduplicated in order."""
        seen: set[str] = set()
        out: list[str] = []
        for term in self.terms:
            if term not in seen:
                seen.add(term)
                out.append(term)
        for _, right in self.replacements:
            if right and right not in seen:
                seen.add(right)
                out.append(right)
        return out


def parse_glossary(entries: list[str] | None) -> ParsedGlossary:
    """Parse glossary entries into replacement rules (`wrong=>right` / `wrong -> right`) and plain terms."""
    replacements: list[tuple[str, str]] = []
    terms: list[str] = []
    seen_terms: set[str] = set()

    if not entries:
        return ParsedGlossary()

    for raw in entries:
        line = str(raw).strip()
        if not line or line.startswith("#"):
            continue

        sep: str | None = None
        if "=>" in line:
            sep = "=>"
        elif "->" in line:
            sep = "->"

        if sep is not None:
            left, right = line.split(sep, 1)
            wrong = left.strip()
            correct = right.strip()
            if wrong and correct:
                replacements.append((wrong, correct))
            elif correct and correct not in seen_terms:
                seen_terms.add(correct)
                terms.append(correct)
        else:
            if line not in seen_terms:
                seen_terms.add(line)
                terms.append(line)

    # Apply longer patterns first to avoid partial shadowing
    replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    return ParsedGlossary(replacements=replacements, terms=terms)


def apply_glossary_replacements(
    text: str,
    entries: list[str] | ParsedGlossary | None,
) -> str:
    """Apply explicit `wrong=>right` glossary replacements to text."""
    if not text or not entries:
        return text
    parsed = entries if isinstance(entries, ParsedGlossary) else parse_glossary(entries)
    out = text
    for wrong, right in parsed.replacements:
        out = out.replace(wrong, right)
    return out


def apply_glossary_to_segments(
    segments: list[dict[str, object]],
    entries: list[str] | ParsedGlossary | None,
) -> list[dict[str, object]]:
    """Return a copy of segments with glossary replacements applied to each segment's text."""
    if not segments or not entries:
        return segments
    parsed = entries if isinstance(entries, ParsedGlossary) else parse_glossary(entries)
    if not parsed.replacements:
        return segments
    updated: list[dict[str, object]] = []
    for seg in segments:
        item = dict(seg)
        if "text" in item and isinstance(item["text"], str):
            item["text"] = apply_glossary_replacements(item["text"], parsed)
        updated.append(item)
    return updated


def build_whisper_initial_prompt(entries: list[str] | ParsedGlossary | None) -> str | None:
    """Build a comma-separated initial_prompt string for Whisper from glossary terms."""
    if not entries:
        return None
    parsed = entries if isinstance(entries, ParsedGlossary) else parse_glossary(entries)
    terms = parsed.prompt_terms
    if not terms:
        return None
    return ", ".join(terms)


def build_llm_glossary_suffix(terms: list[str] | None) -> str:
    """Build the system-prompt suffix instructing the LLM to honor glossary terms."""
    cleaned = [str(t).strip() for t in (terms or []) if str(t).strip()]
    if not cleaned:
        return ""
    return f"\n\n参考专有名词/术语表（遇到同音/谐音错字请优先按此表修正）：{'、'.join(cleaned)}"
