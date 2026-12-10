#!/usr/bin/env python3
"""Bundle MiniLLM source files and directory structure into a single Markdown file."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

GOOGLE_DOCS_MAX_UTF16_CHARS = 1_024_000
DEFAULT_MAX_DOC_CHARS = 980_000
DEFAULT_MAX_FILE_BYTES = 256 * 1024

DEFAULT_INCLUDE_EXTS = {
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".cu",
    ".cuh",
    ".py",
    ".md",
    ".txt",
    ".cmake",
    ".sh",
    ".ps1",
}

DEFAULT_INCLUDE_FILENAMES = {
    "CMakeLists.txt",
    "Makefile",
    "Dockerfile",
}

DEFAULT_EXCLUDE_PREFIXES = (
    ".git/",
    ".github/",
    ".vscode/",
    "build/",
    "build-msvc/",
    "weights/",
    "artifacts/",
    "dist/",
    "__pycache__/",
    "node_modules/",
)

EXT_TO_LANG = {
    ".h": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".py": "python",
    ".md": "markdown",
    ".txt": "text",
    ".cmake": "cmake",
    ".sh": "bash",
    ".ps1": "powershell",
    ".json": "json",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
}


def utf16_len(text: str) -> int:
    """Return length in UTF-16 code units, matching Google Docs character counting."""
    return len(text.encode("utf-16-le")) // 2


def run_git(repo_root: Path, *args: str) -> str | None:
    """Run a git subcommand and return stripped stdout, or None on failure."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sanitize_remote_url(url: str) -> str:
    """Strip embedded credentials from a git remote URL before writing to docs."""
    return re.sub(r"(https?://)[^/@]+@", r"\1", url)


def collect_git_metadata(repo_root: Path) -> dict[str, str]:
    """Collect branch, commit, timestamp, and remote metadata for the bundle header."""
    remote = run_git(repo_root, "remote", "get-url", "origin") or "unknown"
    remote = sanitize_remote_url(remote)

    branch = os.environ.get("GITHUB_REF_NAME") or run_git(
        repo_root, "rev-parse", "--abbrev-ref", "HEAD"
    ) or "unknown"
    commit_sha = run_git(repo_root, "rev-parse", "HEAD") or "unknown"
    short_sha = commit_sha[:7] if commit_sha != "unknown" else "unknown"
    commit_date = run_git(repo_root, "log", "-1", "--format=%cI") or "unknown"
    commit_subject = run_git(repo_root, "log", "-1", "--format=%s") or "unknown"

    return {
        "repo": remote,
        "branch": branch,
        "commit": commit_sha,
        "short_sha": short_sha,
        "date": commit_date,
        "subject": commit_subject,
    }


def list_candidate_files(repo_root: Path, include_untracked: bool) -> list[str]:
    """List repo-relative POSIX file paths from git or filesystem walk."""
    if not include_untracked:
        tracked = run_git(repo_root, "ls-files", "-z")
        if tracked is not None:
            return [p for p in tracked.split("\0") if p]

    files: list[str] = []
    for path in repo_root.rglob("*"):
        if path.is_file():
            files.append(path.relative_to(repo_root).as_posix())
    return files


def should_include(
    rel_posix: str,
    include_exts: set[str],
    exclude_prefixes: tuple[str, ...],
    output_rel: str | None,
) -> bool:
    """Return True if a repository-relative path should be bundled."""
    if output_rel and rel_posix == output_rel:
        return False
    if any(rel_posix.startswith(prefix) for prefix in exclude_prefixes):
        return False

    name = Path(rel_posix).name
    if name in DEFAULT_INCLUDE_FILENAMES:
        return True
    suffix = Path(rel_posix).suffix.lower()
    return suffix in include_exts


def decode_text_file(path: Path, max_bytes: int) -> tuple[str | None, str | None]:
    """Read a text file safely, returning (text, skip_reason)."""
    raw = path.read_bytes()
    if len(raw) > max_bytes:
        return None, f"exceeds max-file-bytes ({len(raw)} > {max_bytes})"
    if b"\x00" in raw:
        return None, "binary file (NUL byte detected)"

    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(encoding)
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            return text, None
        except UnicodeDecodeError:
            continue

    text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n"), None


def build_tree_lines(paths: Iterable[str], root_label: str) -> list[str]:
    """Render an ASCII directory tree from sorted POSIX paths."""
    tree: dict[str, dict] = {}
    for rel_path in paths:
        node = tree
        for part in rel_path.split("/"):
            node = node.setdefault(part, {})

    lines = [f"{root_label}/"]

    def walk(node: dict[str, dict], prefix: str) -> None:
        # Sort directories before files, case-insensitively then exact name.
        items = sorted(
            node.items(),
            key=lambda kv: (0 if kv[1] else 1, kv[0].lower(), kv[0]),
        )
        for idx, (name, children) in enumerate(items):
            is_last = idx == len(items) - 1
            connector = "└── " if is_last else "├── "
            display = f"{name}/" if children else name
            lines.append(f"{prefix}{connector}{display}")
            if children:
                extension = "    " if is_last else "│   "
                walk(children, prefix + extension)

    walk(tree, "")
    return lines


def detect_fence(content: str) -> str:
    """Choose a backtick fence longer than any backtick run inside content."""
    runs = re.findall(r"`{3,}", content)
    max_len = max((len(r) for r in runs), default=2)
    return "`" * max(3, max_len + 1)


def language_for_path(rel_posix: str) -> str:
    """Map a file path to its Markdown code fence language tag."""
    name = Path(rel_posix).name
    if name == "CMakeLists.txt":
        return "cmake"
    if name == "Makefile":
        return "makefile"
    if name == "Dockerfile":
        return "dockerfile"
    return EXT_TO_LANG.get(Path(rel_posix).suffix.lower(), "text")


def render_bundle(
    repo_root: Path,
    file_entries: list[tuple[str, str, int]],
    skipped: list[tuple[str, str]],
    meta: dict[str, str],
) -> str:
    """Assemble the complete Markdown codebase document."""
    included_paths = [rel for rel, _, _ in file_entries]
    tree_text = "\n".join(build_tree_lines(included_paths, repo_root.name))

    total_lines = sum(content.count("\n") + (1 if content and not content.endswith("\n") else 0) for _, content, _ in file_entries)
    total_bytes = sum(size for _, _, size in file_entries)

    parts: list[str] = [
        f"# {repo_root.name} Codebase Snapshot\n\n",
        f"- **Repository**: `{meta['repo']}`\n",
        f"- **Branch**: `{meta['branch']}`\n",
        f"- **Commit**: `{meta['short_sha']}` (`{meta['commit']}`)\n",
        f"- **Commit Date**: `{meta['date']}`\n",
        f"- **Commit Message**: {meta['subject']}\n",
        f"- **Included Files**: {len(file_entries)} files ({total_lines:,} lines, {total_bytes:,} source bytes)\n",
    ]
    if skipped:
        parts.append(f"- **Skipped Files**: {len(skipped)}\n")

    parts.extend(
        [
            "\n## Directory Structure\n\n```text\n",
            tree_text,
            "\n```\n\n## File Index\n\n",
        ]
    )

    for rel, content, size in file_entries:
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        parts.append(f"- `{rel}` ({line_count} lines, {size} bytes)\n")

    if skipped:
        parts.append("\n### Skipped Files\n\n")
        for rel, reason in skipped:
            parts.append(f"- `{rel}`: {reason}\n")

    parts.append("\n## Source Files\n")

    for rel, content, size in file_entries:
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        lang = language_for_path(rel)
        fence = detect_fence(content)
        body = content if content.endswith("\n") else f"{content}\n"
        parts.append(
            f"\n### `{rel}`\n"
            f"- Lines: {line_count} | Bytes: {size}\n\n"
            f"{fence}{lang}\n"
            f"{body}"
            f"{fence}\n"
        )

    return "".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bundle repository source code and tree into a single Markdown file."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to git root or current working directory).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output Markdown file path (required unless --stats-only is set).",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Compute and print bundle stats without writing an output file.",
    )
    parser.add_argument(
        "--include-untracked",
        action="store_true",
        help="Walk filesystem instead of `git ls-files` (includes untracked non-ignored files).",
    )
    parser.add_argument(
        "--include-ext",
        action="append",
        default=[],
        help="Additional file extension to include (e.g. --include-ext .json).",
    )
    parser.add_argument(
        "--exclude-prefix",
        action="append",
        default=[],
        help="Additional path prefix to exclude (e.g. --exclude-prefix assets/).",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Skip single files larger than this byte count (default: {DEFAULT_MAX_FILE_BYTES}).",
    )
    parser.add_argument(
        "--max-doc-chars",
        type=int,
        default=DEFAULT_MAX_DOC_CHARS,
        help=f"Fail if bundled UTF-16 character count exceeds this limit (default: {DEFAULT_MAX_DOC_CHARS}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.stats_only and args.output is None:
        print("Error: --output/-o is required unless --stats-only is specified.", file=sys.stderr)
        return 2

    cwd = Path.cwd().resolve()
    if args.repo_root is not None:
        repo_root = args.repo_root.resolve()
    else:
        git_root = run_git(cwd, "rev-parse", "--show-toplevel")
        repo_root = Path(git_root).resolve() if git_root else cwd

    extra_exts = {
        ext if ext.startswith(".") else f".{ext}"
        for ext in (e.lower() for e in args.include_ext)
    }
    include_exts = DEFAULT_INCLUDE_EXTS | extra_exts
    exclude_prefixes = DEFAULT_EXCLUDE_PREFIXES + tuple(
        p if p.endswith("/") else f"{p}/" for p in args.exclude_prefix
    )

    output_rel: str | None = None
    if args.output is not None:
        resolved_out = args.output.resolve()
        try:
            output_rel = resolved_out.relative_to(repo_root).as_posix()
        except ValueError:
            output_rel = None

    candidates = sorted(set(list_candidate_files(repo_root, args.include_untracked)))
    selected = [
        rel
        for rel in candidates
        if should_include(rel, include_exts, exclude_prefixes, output_rel)
    ]

    file_entries: list[tuple[str, str, int]] = []
    skipped: list[tuple[str, str]] = []
    for rel in selected:
        full_path = repo_root / rel
        if not full_path.is_file():
            continue
        size = full_path.stat().st_size
        text, skip_reason = decode_text_file(full_path, args.max_file_bytes)
        if skip_reason is not None or text is None:
            skipped.append((rel, skip_reason or "unreadable"))
            continue
        file_entries.append((rel, text, size))

    if not file_entries:
        print("Error: no source files matched inclusion criteria.", file=sys.stderr)
        return 1

    meta = collect_git_metadata(repo_root)
    bundle = render_bundle(repo_root, file_entries, skipped, meta)

    doc_utf16_chars = utf16_len(bundle)
    pct = doc_utf16_chars / GOOGLE_DOCS_MAX_UTF16_CHARS * 100.0
    print(
        f"Bundled {len(file_entries)} files | "
        f"{doc_utf16_chars:,} UTF-16 chars ({pct:.1f}% of Google Docs 1,024,000-char limit) | "
        f"{len(bundle.encode('utf-8')):,} UTF-8 bytes"
    )

    if doc_utf16_chars > args.max_doc_chars:
        print(
            f"Error: bundle exceeds --max-doc-chars ({doc_utf16_chars:,} > {args.max_doc_chars:,}). "
            "Exclude older directories (e.g. --exclude-prefix experiments/) or raise limit.",
            file=sys.stderr,
        )
        return 1

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(bundle, encoding="utf-8", newline="\n")
        print(f"Wrote bundle to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
