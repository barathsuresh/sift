"""Code chunking for sift.

Uses tree-sitter (via tree-sitter-languages) to parse source files into
syntax trees and split them into semantically meaningful chunks
(functions, classes, methods) rather than naive line-based splits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from tree_sitter_language_pack import get_parser

MAX_CHUNK_LINES = 150

EXT_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".go": "go",
    ".java": "java",
    ".rb": "ruby",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cs": "csharp",
    ".rs": "rust",
    ".php": "php",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
}

# Node types that represent a class-like container per language. Empty
# set means the language has no such grouping (e.g. plain C: structs
# don't hold methods, so every function is a top-level chunk).
CONTAINER_TYPES = {
    "python": {"class_definition"},
    "javascript": {"class_declaration"},
    "typescript": {"class_declaration"},
    "go": {"type_declaration"},
    "java": {"class_declaration", "interface_declaration"},
    "ruby": {"class", "module"},
    "c": set(),
    "cpp": {"class_specifier", "struct_specifier"},
    "csharp": {"class_declaration", "interface_declaration", "struct_declaration"},
    "rust": {"impl_item"},
    "php": {"class_declaration"},
    "kotlin": {"class_declaration"},
    "scala": {"class_definition", "object_definition"},
}

# Node types that represent a function/method per language.
FUNCTION_TYPES = {
    "python": {"function_definition"},
    "javascript": {"function_declaration", "method_definition"},
    "typescript": {"function_declaration", "method_definition"},
    "go": {"function_declaration", "method_declaration"},
    "java": {"method_declaration", "constructor_declaration"},
    "ruby": {"method", "singleton_method"},
    "c": {"function_definition"},
    "cpp": {"function_definition"},
    "csharp": {"method_declaration", "constructor_declaration"},
    "rust": {"function_item"},
    "php": {"method_declaration", "function_definition"},
    "kotlin": {"function_declaration"},
    "scala": {"function_definition"},
}

# Wrapper node types whose single named child is the "real" definition
# (e.g. python decorators). Maps language -> wrapper type.
DECORATED_TYPES = {
    "python": "decorated_definition",
}


class UnsupportedLanguageError(ValueError):
    """Raised only if a real tree-sitter parse fails outright. Files
    with no language mapping no longer raise this — they fall back to
    generic line-window chunking in chunk_file, so any text file is
    indexable, not just the languages tree-sitter has a grammar for."""


class BinaryFileError(ValueError):
    """Raised for files that aren't valid UTF-8 text at all (images,
    compiled artifacts, etc.) — these can't be chunked as either code
    or generic text, so the caller should skip them."""


def _is_binary(source: bytes) -> bool:
    """Best-effort binary sniff: a NUL byte in the first 8KB, or a
    decode failure, both strongly indicate non-text content. Cheap and
    good enough — false positives just mean a rare weird-but-textual
    file gets skipped rather than indexed as garbage."""
    if b"\x00" in source[:8192]:
        return True
    try:
        source.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _chunk_generic_text(
    file_path: Path,
    source: bytes,
    git_sha: Optional[str],
    max_lines: int = MAX_CHUNK_LINES,
) -> list[dict]:
    """Fallback for any text file with no tree-sitter language mapping
    (markdown, YAML, JSON, plain config, ...): fixed-line-window
    chunks, no function/class structure to extract since there isn't
    any. Reuses the same per-chunk line budget as oversized functions
    do, so chunk sizes stay consistent across the whole pipeline."""
    lines = source.decode("utf-8", errors="replace").split("\n")
    chunks = []
    for offset in range(0, len(lines), max_lines):
        piece = lines[offset : offset + max_lines]
        chunks.append(
            {
                "file_path": str(file_path),
                "start_line": offset + 1,
                "end_line": offset + len(piece),
                "function_name": None,
                "class_name": None,
                "language": "text",
                "git_sha": git_sha,
                "content": "\n".join(piece),
            }
        )
    return chunks


def _node_text(node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _unwrap_decorated(node, language: str):
    """If node is a decorator wrapper, return the inner definition node."""
    wrapper_type = DECORATED_TYPES.get(language)
    if wrapper_type and node.type == wrapper_type:
        for child in node.named_children:
            if child.type in FUNCTION_TYPES[language] | CONTAINER_TYPES[language]:
                return child
    return node


def _get_name(node, source: bytes) -> Optional[str]:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return None
    return _node_text(name_node, source)


def _c_like_function_name(node, source: bytes) -> Optional[str]:
    """C/C++ function_definition nodes have no "name" field directly —
    the identifier is nested inside a chain of declarator fields (e.g.
    function_declarator -> identifier, or pointer_declarator ->
    function_declarator -> identifier for a pointer return type).
    Walks the declarator chain to find it, bounded so a grammar shape
    surprise can't loop forever.
    """
    current = node
    for _ in range(10):
        declarator = current.child_by_field_name("declarator")
        if declarator is None:
            return None
        if declarator.type in ("identifier", "field_identifier"):
            return _node_text(declarator, source)
        current = declarator
    return None


def _kotlin_name(node, source: bytes) -> Optional[str]:
    """Kotlin's grammar exposes no "name" field on function_declaration /
    class_declaration — the identifier is just the first
    simple_identifier/type_identifier child after the keyword."""
    for child in node.children:
        if child.type in ("simple_identifier", "type_identifier"):
            return _node_text(child, source)
    return None


def _rust_impl_type_name(node, source: bytes) -> Optional[str]:
    """Rust methods live in a separate `impl Foo { ... }` block, not
    inside the struct itself — the target type is impl_item's "type"
    field, not a "name" field."""
    type_node = node.child_by_field_name("type")
    if type_node is None:
        return None
    return _node_text(type_node, source)


def _kotlin_name(node, source: bytes) -> Optional[str]:
    """Kotlin class_declaration / function_declaration expose their name as
    a type_identifier / simple_identifier child, not a "name" field, so
    _get_name (child_by_field_name) returns None. Take the first such
    child. For an extension function (`fun Foo.bar()`) the receiver is a
    user_type wrapper, not a bare identifier, so the function's own
    simple_identifier is still the first match."""
    for child in node.named_children:
        if child.type in ("simple_identifier", "type_identifier"):
            return _node_text(child, source)
    return None


def _get_function_name(node, source: bytes, language: str) -> Optional[str]:
    if language in ("c", "cpp"):
        return _c_like_function_name(node, source)
    if language == "kotlin":
        return _kotlin_name(node, source)
    return _get_name(node, source)


def _get_container_name(node, source: bytes, language: str) -> Optional[str]:
    if language == "rust" and node.type == "impl_item":
        return _rust_impl_type_name(node, source)
    if language == "kotlin":
        return _kotlin_name(node, source)
    return _get_name(node, source)


def _go_receiver_type(node, source: bytes) -> Optional[str]:
    """Best-effort extraction of the receiver type name for a Go method."""
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return None
    text = _node_text(receiver, source)
    # crude parse: "(r *MyType)" or "(r MyType)"
    inner = text.strip("()")
    parts = inner.split()
    if not parts:
        return None
    type_part = parts[-1].lstrip("*")
    return type_part or None


def _container_body(node, language: str):
    """Return the node holding a container's member children, if any."""
    body = node.child_by_field_name("body")
    if body is not None:
        return body
    # fallback: look for a block-like named child
    for child in node.named_children:
        if child.type in {"block", "class_body", "body"}:
            return child
    return None


def _make_raw_chunk(
    node,
    source: bytes,
    file_path: Path,
    language: str,
    function_name: Optional[str],
    class_name: Optional[str],
    git_sha: Optional[str],
) -> dict:
    return {
        "file_path": str(file_path),
        "start_line": node.start_point[0] + 1,
        "end_line": node.end_point[0] + 1,
        "function_name": function_name,
        "class_name": class_name,
        "language": language,
        "git_sha": git_sha,
        "content": _node_text(node, source),
    }


def _extract_signature_lines(content_lines: list[str], language: str) -> list[str]:
    """Best-effort signature (+ docstring, for python) to keep as context
    when a chunk gets split into sub-chunks."""
    if not content_lines:
        return []
    sig_lines = [content_lines[0]]

    if language == "python":
        i = 1
        if i < len(content_lines):
            stripped = content_lines[i].strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                quote = stripped[:3]
                sig_lines.append(content_lines[i])
                closed = stripped.endswith(quote) and len(stripped) > 3
                i += 1
                while not closed and i < len(content_lines):
                    sig_lines.append(content_lines[i])
                    if content_lines[i].strip().endswith(quote):
                        closed = True
                    i += 1

    return sig_lines


def _split_large_chunk(chunk: dict, language: str, max_lines: int = MAX_CHUNK_LINES) -> list[dict]:
    """Split an oversized chunk into <= max_lines pieces. Every piece
    after the first gets the original signature (+ docstring, for
    python) prepended, so a sub-chunk found via search still carries
    enough context to identify which function it came from."""
    lines = chunk["content"].split("\n")
    if len(lines) <= max_lines:
        return [chunk]

    sig_lines = _extract_signature_lines(lines, language)
    body_lines = lines[len(sig_lines) :]
    body_max = max(max_lines - len(sig_lines), 1)

    sub_chunks = []
    start_line = chunk["start_line"]
    for offset in range(0, len(body_lines), body_max):
        piece = body_lines[offset : offset + body_max]
        piece_start_line = start_line + len(sig_lines) + offset
        piece_end_line = piece_start_line + len(piece) - 1
        if offset == 0:
            piece_start_line = start_line
        sub_content = "\n".join(sig_lines + piece) if offset != 0 else "\n".join(lines[: len(sig_lines) + len(piece)])
        sub_chunk = dict(chunk)
        sub_chunk["content"] = sub_content
        sub_chunk["start_line"] = piece_start_line
        sub_chunk["end_line"] = piece_end_line
        sub_chunks.append(sub_chunk)

    return sub_chunks


def _add_header(chunk: dict) -> dict:
    header_lines = [f"# File: {chunk['file_path']}, Function: {chunk['function_name']}"]
    container_header = chunk.get("container_header")
    if container_header:
        header_lines.append(f"# Container: {container_header}")
    chunk["content"] = "\n".join(header_lines) + "\n" + chunk["content"]
    return chunk


def _extract_container_header(header_node, body, source: bytes) -> str:
    """Text from the container's outermost node (decorators/annotations
    included, for languages where those are separate wrapper/sibling
    nodes) up to its body — i.e. everything a per-method chunk would
    otherwise silently lose: class-level decorators, annotations,
    base/interface clauses, generic params. Deliberately not tied to
    any specific decorator/annotation meaning (routes, DI, ORM, ...) —
    whatever the class header says, in whatever language, gets kept.

    Best-effort: any parse-shape surprise falls back to "" rather than
    raising, since losing this context is far better than breaking
    ingestion for the file.
    """
    try:
        if body is None or header_node is None:
            return ""
        start, end = header_node.start_byte, body.start_byte
        if end <= start:
            return ""
        return source[start:end].decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _collect_from_container(
    container_node,
    source: bytes,
    file_path: Path,
    language: str,
    git_sha: Optional[str],
    header_node=None,
) -> list[dict]:
    class_name = _get_container_name(container_node, source, language)
    body = _container_body(container_node, language)
    container_header = _extract_container_header(header_node or container_node, body, source)
    chunks: list[dict] = []

    member_nodes = []
    if body is not None:
        for child in body.named_children:
            resolved = _unwrap_decorated(child, language)
            if resolved.type in FUNCTION_TYPES[language]:
                member_nodes.append(resolved)

    if not member_nodes:
        # No methods found (e.g. a data class / interface) -> chunk the
        # whole container as a single unit. Its own text already
        # includes the header, so container_header isn't needed here.
        raw = _make_raw_chunk(
            container_node, source, file_path, language, None, class_name, git_sha
        )
        chunks.extend(_split_large_chunk(raw, language))
        return chunks

    for member in member_nodes:
        func_name = _get_function_name(member, source, language)
        member_class_name = class_name
        if language == "go":
            receiver_type = _go_receiver_type(member, source)
            if receiver_type:
                member_class_name = receiver_type
        raw = _make_raw_chunk(
            member, source, file_path, language, func_name, member_class_name, git_sha
        )
        if container_header:
            raw["container_header"] = container_header
        chunks.extend(_split_large_chunk(raw, language))

    return chunks


def chunk_file(
    file_path: str | Path,
    git_sha: Optional[str] = None,
    source: Optional[bytes] = None,
) -> list[dict]:
    """Parse a source file and return a list of chunk dicts.

    Chunks are split by top-level function/method/class for any
    language with a tree-sitter mapping in EXT_LANGUAGE. Any other text
    file (markdown, YAML, JSON, plain config, ...) falls back to
    generic fixed-line-window chunking instead of raising — every text
    file is indexable this way, not just ones tree-sitter understands.
    Binary files (BinaryFileError) are the only thing this refuses.

    Chunks over MAX_CHUNK_LINES are further split, with the original
    signature (and docstring, for python) prepended to each sub-chunk
    for context. Every chunk's content gets a "# File: ..., Function:
    ..." header line prepended before being returned.
    """
    file_path = Path(file_path)

    if source is None:
        source = file_path.read_bytes()

    language = EXT_LANGUAGE.get(file_path.suffix.lower())

    if language is None:
        if _is_binary(source):
            raise BinaryFileError(f"Binary or non-text file, skipped: {file_path}")
        return [_add_header(c) for c in _chunk_generic_text(file_path, source, git_sha)]

    parser = get_parser(language)
    tree = parser.parse(source)
    root = tree.root_node

    chunks: list[dict] = []

    for top_node in root.named_children:
        node = _unwrap_decorated(top_node, language)

        if node.type in CONTAINER_TYPES[language]:
            chunks.extend(
                _collect_from_container(
                    node, source, file_path, language, git_sha, header_node=top_node
                )
            )
        elif node.type in FUNCTION_TYPES[language]:
            func_name = _get_function_name(node, source, language)
            # Go methods (func (s *Server) Handle()) are top-level
            # nodes, not container members -- this is the only place
            # a Go receiver type is ever resolved into class_name.
            class_name = _go_receiver_type(node, source) if language == "go" else None
            raw = _make_raw_chunk(
                node, source, file_path, language, func_name, class_name, git_sha
            )
            chunks.extend(_split_large_chunk(raw, language))

    return [_add_header(c) for c in chunks]
