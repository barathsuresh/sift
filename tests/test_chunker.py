"""Tests for sift.chunker — no network/DB needed, pure parsing logic."""

from __future__ import annotations

from pathlib import Path

import pytest

from sift.chunker import (
    BinaryFileError,
    MAX_CHUNK_LINES,
    chunk_file,
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_python_function_and_class(tmp_path):
    path = _write(
        tmp_path,
        "sample.py",
        "def top_level():\n"
        "    return 1\n"
        "\n"
        "class Foo:\n"
        "    def method_a(self):\n"
        "        return 'a'\n"
        "\n"
        "    def method_b(self):\n"
        "        return 'b'\n",
    )
    chunks = chunk_file(path)
    names = {c["function_name"] for c in chunks}
    assert names == {"top_level", "method_a", "method_b"}

    method_a = next(c for c in chunks if c["function_name"] == "method_a")
    assert method_a["class_name"] == "Foo"
    top_level = next(c for c in chunks if c["function_name"] == "top_level")
    assert top_level["class_name"] is None


def test_python_decorator_container_header(tmp_path):
    path = _write(
        tmp_path,
        "sample.py",
        "@some_decorator('/items')\n"
        "class ItemController:\n"
        "    def list_items(self):\n"
        "        return []\n",
    )
    chunks = chunk_file(path)
    chunk = next(c for c in chunks if c["function_name"] == "list_items")
    assert "@some_decorator" in chunk["content"]
    assert "# Container:" in chunk["content"]


def test_java_class_annotation_reaches_every_method(tmp_path):
    path = _write(
        tmp_path,
        "sample.java",
        "@RestController\n"
        '@RequestMapping("/api/things")\n'
        "public class ThingController {\n"
        "    @GetMapping(\"/{id}\")\n"
        "    public Thing getThing(String id) {\n"
        "        return service.find(id);\n"
        "    }\n"
        "\n"
        "    @GetMapping\n"
        "    public java.util.List<Thing> listThings() {\n"
        "        return service.all();\n"
        "    }\n"
        "}\n",
    )
    chunks = chunk_file(path)
    assert len(chunks) == 2
    for chunk in chunks:
        assert '@RequestMapping("/api/things")' in chunk["content"]
        assert chunk["class_name"] == "ThingController"


def test_c_top_level_function_name_extracted(tmp_path):
    path = _write(
        tmp_path,
        "sample.c",
        "int add(int a, int b) {\n    return a + b;\n}\n",
    )
    chunks = chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0]["function_name"] == "add"
    assert chunks[0]["class_name"] is None


def test_cpp_class_method_name_and_class(tmp_path):
    path = _write(
        tmp_path,
        "sample.cpp",
        "class Foo {\npublic:\n    int bar(int x) { return x; }\n};\n",
    )
    chunks = chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0]["function_name"] == "bar"
    assert chunks[0]["class_name"] == "Foo"


def test_c_sharp_class_and_method(tmp_path):
    path = _write(
        tmp_path,
        "sample.cs",
        "class Foo {\n    public int Bar(int x) {\n        return x;\n    }\n}\n",
    )
    chunks = chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0]["function_name"] == "Bar"
    assert chunks[0]["class_name"] == "Foo"


def test_rust_impl_type_used_as_class_name(tmp_path):
    path = _write(
        tmp_path,
        "sample.rs",
        "struct Foo { x: i32 }\n"
        "impl Foo {\n"
        "    fn bar(&self) -> i32 { self.x }\n"
        "}\n"
        "fn top_level() -> i32 { 1 }\n",
    )
    chunks = chunk_file(path)
    bar = next(c for c in chunks if c["function_name"] == "bar")
    assert bar["class_name"] == "Foo"
    top_level = next(c for c in chunks if c["function_name"] == "top_level")
    assert top_level["class_name"] is None


def test_php_class_method(tmp_path):
    path = _write(
        tmp_path,
        "sample.php",
        "<?php\nclass Foo {\n    function bar($x) {\n        return $x;\n    }\n}\n",
    )
    chunks = chunk_file(path)
    assert chunks[0]["function_name"] == "bar"
    assert chunks[0]["class_name"] == "Foo"


def test_kotlin_class_method(tmp_path):
    path = _write(
        tmp_path,
        "sample.kt",
        "class Foo {\n    fun bar(x: Int): Int {\n        return x\n    }\n}\n",
    )
    chunks = chunk_file(path)
    assert chunks[0]["function_name"] == "bar"
    assert chunks[0]["class_name"] == "Foo"


def test_scala_class_method(tmp_path):
    path = _write(
        tmp_path,
        "sample.scala",
        "class Foo {\n    def bar(x: Int): Int = x\n}\n",
    )
    chunks = chunk_file(path)
    assert chunks[0]["function_name"] == "bar"
    assert chunks[0]["class_name"] == "Foo"


def test_go_receiver_type_used_as_class_name(tmp_path):
    path = _write(
        tmp_path,
        "sample.go",
        "package main\n"
        "\n"
        "type Server struct {\n"
        "	name string\n"
        "}\n"
        "\n"
        "func (s *Server) Handle() string {\n"
        "	return s.name\n"
        "}\n",
    )
    chunks = chunk_file(path)
    handle = next(c for c in chunks if c["function_name"] == "Handle")
    assert handle["class_name"] == "Server"


def test_ruby_class_header_included(tmp_path):
    path = _write(
        tmp_path,
        "sample.rb",
        "class VideosController < ApplicationController\n"
        "  def index\n"
        "    render json: []\n"
        "  end\n"
        "end\n",
    )
    chunks = chunk_file(path)
    chunk = next(c for c in chunks if c["function_name"] == "index")
    assert "< ApplicationController" in chunk["content"]


def test_unmapped_extension_falls_back_to_generic_text(tmp_path):
    path = _write(tmp_path, "sample.txt", "line one\nline two\nline three\n")
    chunks = chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0]["language"] == "text"
    assert chunks[0]["function_name"] is None
    assert "line one" in chunks[0]["content"]


def test_generic_text_fallback_splits_large_files(tmp_path):
    lines = "\n".join(f"line {i}" for i in range(MAX_CHUNK_LINES * 2))
    path = _write(tmp_path, "notes.md", lines)
    chunks = chunk_file(path)
    assert len(chunks) > 1
    assert all(c["language"] == "text" for c in chunks)


def test_binary_file_raises(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"\x00\x01\x02\xff\xfe\x00binary garbage")
    with pytest.raises(BinaryFileError):
        chunk_file(path)


def test_large_function_gets_split(tmp_path):
    body_lines = "\n".join(f"    x{i} = {i}" for i in range(MAX_CHUNK_LINES * 2))
    path = _write(tmp_path, "sample.py", f"def big():\n{body_lines}\n")
    chunks = chunk_file(path)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["function_name"] == "big"
        # header + up to MAX_CHUNK_LINES of body, generously bounded
        assert len(chunk["content"].splitlines()) <= MAX_CHUNK_LINES + 5


def test_every_chunk_gets_file_header(tmp_path):
    path = _write(tmp_path, "sample.py", "def foo():\n    pass\n")
    chunks = chunk_file(path)
    assert all(c["content"].startswith("# File:") for c in chunks)
