import hashlib
import re

from docsearch.config import IndexConfig
from docsearch.schemas import Chunk

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _slug(value: str) -> str:
    slug = re.sub(r"[^\w]+", "-", value.strip().lower(), flags=re.UNICODE)
    return slug.strip("-") or "section"


def _split_text(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    if not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def chunk_markdown(relative_path: str, markdown: str, config: IndexConfig) -> list[Chunk]:
    """Split Markdown bodies while retaining their hierarchical heading context."""
    # Reserve two special tokens and approximate 4 characters per token.
    effective_chars = max(1, (config.max_tokens - 2) * 4)
    chunk_chars = min(config.chunk_chars, effective_chars)
    overlap_chars = min(config.chunk_overlap_chars, chunk_chars - 1)

    sections: list[tuple[str | None, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []

    def save_section() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            heading = " > ".join(title for _, title in heading_stack) or None
            sections.append((heading, body))
        current_lines.clear()

    for line in markdown.splitlines():
        match = HEADING_PATTERN.match(line)
        if match is None:
            current_lines.append(line)
            continue
        save_section()
        level = len(match.group(1))
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, match.group(2).strip()))
    save_section()

    chunks: list[Chunk] = []
    for section_index, (heading, section_text) in enumerate(sections):
        if not section_text.strip():
            continue
        heading_text = f"{heading}\n\n" if heading else ""
        context_budget = min(len(heading_text), max(0, chunk_chars // 3))
        visible_heading = heading_text[:context_budget]
        content_budget = chunk_chars - len(visible_heading)
        if content_budget <= 0:
            visible_heading = ""
            content_budget = chunk_chars
        content_overlap = min(overlap_chars, content_budget - 1)
        content_chunks = _split_text(section_text, content_budget, content_overlap)
        text_chunks = [f"{visible_heading}{content}" for content in content_chunks]
        for local_index, text in enumerate(text_chunks):
            heading_slug = _slug(heading) if heading else "document"
            raw_id = f"{relative_path}#{heading_slug}#{section_index}#{local_index}#chunking-v{2}"
            digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
            chunk_id = f"{relative_path}#{digest}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_path=relative_path,
                    heading=heading,
                    text=text,
                )
            )
    return chunks
