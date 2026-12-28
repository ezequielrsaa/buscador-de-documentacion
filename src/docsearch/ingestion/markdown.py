from collections.abc import Iterator
from pathlib import Path

from docsearch.exceptions import DocSearchError


def read_markdown(path: Path, root: Path) -> tuple[str, str]:
    """Read one UTF-8 Markdown file and return a relative path and text."""
    if path.is_symlink():
        raise DocSearchError(f"Symlinks are not followed: {path}")

    try:
        resolved_root = root.resolve(strict=True)
        resolved_path = path.resolve(strict=True)
    except OSError as exc:
        raise DocSearchError(f"Unable to resolve Markdown path: {path}") from exc

    if resolved_path == resolved_root or resolved_root not in resolved_path.parents:
        raise DocSearchError(f"Markdown path is outside the source root: {path}")

    try:
        text = resolved_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocSearchError(f"Invalid UTF-8 in Markdown file: {resolved_path}") from exc
    except OSError as exc:
        raise DocSearchError(f"Unable to read Markdown file: {resolved_path}") from exc

    relative = resolved_path.relative_to(resolved_root).as_posix()
    return relative, text


def read_markdown_tree(root: Path) -> Iterator[tuple[str, str]]:
    """Yield Markdown documents below root in deterministic relative-path order."""
    if not root.exists():
        raise DocSearchError(f"Source folder does not exist: {root}")
    if not root.is_dir():
        raise DocSearchError(f"Source path is not a folder: {root}")

    paths = sorted(
        (path for path in root.rglob("*.md") if path.is_file() and not path.is_symlink()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    for path in paths:
        yield read_markdown(path, root)
