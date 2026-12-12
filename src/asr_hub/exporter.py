"""Multi-format transcript exporter (TXT, Markdown, SRT, WebVTT)."""

from __future__ import annotations

from typing import Any

EXPORT_MIME_TYPES: dict[str, str] = {
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
}


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp `HH:MM:SS,mmm`."""
    ms_total = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds as WebVTT timestamp `HH:MM:SS.mmm`."""
    ms_total = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def format_short_timestamp(seconds: float) -> str:
    """Format seconds as `MM:SS` or `HH:MM:SS`."""
    total = max(0, int(float(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _normalize_cues(record: dict[str, Any]) -> list[tuple[float, float, str]]:
    segments = record.get("segments") or []
    cues: list[tuple[float, float, str]] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start_s = max(0.0, float(seg.get("start_s") or 0.0))
        end_s = float(seg.get("end_s") or 0.0)
        if end_s <= start_s:
            end_s = start_s + 1.0
        cues.append((start_s, end_s, text))

    if cues:
        return cues

    fallback_text = str(record.get("raw_text") or record.get("text") or "").strip()
    if not fallback_text:
        return []
    duration = float(record.get("duration_seconds") or 0.0)
    end_s = duration if duration > 0 else 5.0
    return [(0.0, end_s, fallback_text)]


def _export_txt(record: dict[str, Any]) -> str:
    if record.get("mode") == "compare" and record.get("results"):
        blocks: list[str] = []
        for item in record["results"]:
            if not isinstance(item, dict):
                continue
            prov = item.get("provider", "unknown")
            body = item.get("text", "") if item.get("ok") else f"ERROR: {item.get('error', '')}"
            blocks.append(f"[{prov}]\n{body}")
        if record.get("refined_text"):
            blocks.append(f"[LLM]\n{record['refined_text']}")
        return "\n\n".join(blocks)
    return str(record.get("refined_text") or record.get("raw_text") or record.get("text") or "")


def _export_md(record: dict[str, Any]) -> str:
    title = str(record.get("filename") or "转写结果")
    lines: list[str] = [f"# {title}", ""]

    meta: list[str] = []
    if record.get("created_at"):
        meta.append(f"- **时间**: {record['created_at']}")
    if record.get("duration_seconds"):
        meta.append(f"- **时长**: {float(record['duration_seconds']):.2f}s")
    if record.get("provider"):
        meta.append(f"- **引擎**: {record['provider']}")
    if record.get("llm_mode") and record["llm_mode"] != "none":
        model = f" ({record['llm_model']})" if record.get("llm_model") else ""
        meta.append(f"- **LLM 处理**: {record['llm_mode']}{model}")
    if meta:
        lines.extend(meta)
        lines.append("")

    refined = str(record.get("refined_text") or "").strip()
    if refined:
        lines.append("## LLM 整理结果")
        lines.append("")
        lines.append(refined)
        lines.append("")

    if record.get("mode") == "compare" and record.get("results"):
        lines.append("## 多引擎对比")
        lines.append("")
        for item in record["results"]:
            if not isinstance(item, dict):
                continue
            prov = item.get("label") or item.get("provider") or "unknown"
            lines.append(f"### {prov}")
            lines.append("")
            if item.get("ok"):
                lines.append(str(item.get("text") or ""))
            else:
                lines.append(f"> 失败: {item.get('error', '')}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    lines.append("## 转写原文")
    lines.append("")
    segments = record.get("segments") or []
    if segments:
        seg_lines: list[str] = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            ts = format_short_timestamp(float(seg.get("start_s") or 0.0))
            seg_lines.append(f"- `[{ts}]` {text}")
        if seg_lines:
            lines.extend(seg_lines)
        else:
            lines.append(str(record.get("raw_text") or record.get("text") or ""))
    else:
        lines.append(str(record.get("raw_text") or record.get("text") or ""))

    return "\n".join(lines).rstrip() + "\n"


def _export_srt(record: dict[str, Any]) -> str:
    cues = _normalize_cues(record)
    blocks: list[str] = []
    for idx, (start_s, end_s, text) in enumerate(cues, start=1):
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}\n"
            f"{text}"
        )
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def _export_vtt(record: dict[str, Any]) -> str:
    cues = _normalize_cues(record)
    blocks: list[str] = ["WEBVTT"]
    for start_s, end_s, text in cues:
        blocks.append(
            f"{format_vtt_timestamp(start_s)} --> {format_vtt_timestamp(end_s)}\n"
            f"{text}"
        )
    return "\n\n".join(blocks) + "\n"


def export_transcript(record: dict[str, Any], fmt: str) -> str:
    """Export a job/transcript record into `txt`, `md`, `srt`, or `vtt`."""
    kind = (fmt or "txt").strip().lower()
    if kind == "txt":
        return _export_txt(record)
    if kind == "md":
        return _export_md(record)
    if kind == "srt":
        return _export_srt(record)
    if kind == "vtt":
        return _export_vtt(record)
    raise ValueError(f"Unsupported export format '{fmt}'. Valid: {', '.join(EXPORT_MIME_TYPES)}")
