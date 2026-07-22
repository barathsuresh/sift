"""CLI entry point for sift.

Defines the Typer app and its commands (e.g. `sift index`, `sift ask`,
`sift search`). Wires together ingest, retriever, and generator modules,
and handles user-facing output via rich.
"""

from __future__ import annotations

import os
import threading
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", category=FutureWarning, module="tree_sitter")

import typer
from dotenv import load_dotenv
from prompt_toolkit import Application
from prompt_toolkit.completion import Completer, Completion, ThreadedCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.filters import Condition
from prompt_toolkit.layout import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    Window,
)
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame, TextArea
from rich.box import ROUNDED
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.syntax import Syntax
from rich.theme import Theme
from rich.tree import Tree

# Must run before importing sift.generator: its CHAT_MODEL default is
# resolved from os.environ at import time, so .env has to be loaded first.
load_dotenv()

from sift import db, embedder, generator, ingest, retriever  # noqa: E402

# One palette, reused everywhere: rich markup ([brand], [accent], ...),
# the prompt_toolkit input styling below, and the ASCII logo. Change a
# hex here and every surface (prompts, panels, tables, progress bars)
# picks it up.
BRAND = "#c678dd"  # magenta — sift's identity color (logo, headers)
ACCENT = "#61afef"  # blue — interactive/active elements (prompt, borders)
SUCCESS = "#98c379"  # green
ERROR = "#e06c75"  # red
WARNING = "#e5c07b"  # yellow
MUTED = "#5c6370"  # gray — hint text, secondary info

THEME = Theme(
    {
        "brand": f"bold {BRAND}",
        "accent": ACCENT,
        "success": SUCCESS,
        "error": f"bold {ERROR}",
        "warning": WARNING,
        "muted": MUTED,
    }
)

app = typer.Typer(help="sift: code RAG CLI tool")
console = Console(theme=THEME)

REPL_HISTORY_FILE = Path.home() / ".sift_history"
MAX_CONVERSATION_TURNS = 5
REPL_SLASH_COMMANDS = [
    "/index",
    "/repo",
    "/model",
    "/show",
    "/k",
    "/login",
    "/logout",
    "/whoami",
    "/db-url",
    "/clear",
    "/help",
    "/exit",
    "/quit",
]

INPUT_STYLE = Style.from_dict(
    {
        "prompt": f"fg:{ACCENT} bold",
        "input-text": "fg:#ffffff bold",
        "completion-menu.completion": f"bg:#2c313a fg:#abb2bf",
        "completion-menu.completion.current": f"bg:{ACCENT} fg:#282c34 bold",
    }
)

REPL_HELP = """[brand]Commands:[/brand]
  /index <path> [name]   ingest, chunk, store, and embed a repo (incremental by
                          default; add --force to re-index everything). Sets it
                          as the active repo when done.
  /repo <name>   switch to (or show) the active repo (also clears conversation memory,
                 persisted — new sessions resume the last repo used)
  /model         show current chat model (type /model <name> — matches from the
                 live NIM catalog appear as you type, Tab/arrows + Enter to pick)
  /model <id>    switch the chat model directly, by id, for this session (saved
                 as the default for future sessions too)
  /show <n>      pretty-print the nth source from the last answer, with syntax highlighting
  /k             show current sources-per-question setting
  /k <n>         pin sources-per-question to a fixed count
  /k auto        use dynamic score-based cutoff (default)
  /login <key>   save NVIDIA API key (omit key to be prompted, input hidden)
  /logout        remove saved NVIDIA API key
  /whoami        show login + database status
  /db-url <url>  show/set/clear the saved DATABASE_URL (use "clear" to remove)
  /clear         clear conversation memory (follow-up context) for the active repo
  /help          show this message
  /exit          leave (q or Ctrl-C / Ctrl-D also work)

Anything else is a question against the active repo. Answers stream as they
generate. Tab / typing pops up a completion menu for commands, repo names, and
(after "/model ") model ids. Conversation output is normal terminal scrollback,
so your terminal's native mouse scroll and text selection/copy just work."""


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """sift: code RAG CLI tool."""
    if ctx.invoked_subcommand is None:
        repl()


@app.command()
def login(
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="NVIDIA API key (omit to be prompted, input hidden)"
    ),
) -> None:
    """Save your NVIDIA API key (~/.sift_config.json, mode 600) for future sessions."""
    if not api_key:
        api_key = typer.prompt("NVIDIA API key", hide_input=True)
    api_key = api_key.strip()
    if not api_key:
        console.print("[error]Empty API key, not saved.[/error]")
        raise typer.Exit(code=1)
    generator.save_api_key(api_key)
    console.print(f"[success]Logged in.[/success] Key saved to {generator.CONFIG_PATH}")


@app.command()
def logout() -> None:
    """Remove the saved NVIDIA API key."""
    generator.clear_api_key()
    console.print("[success]Logged out.[/success] Saved API key removed.")


@app.command()
def whoami() -> None:
    """Show whether an NVIDIA API key is currently active, and where it came from."""
    if os.environ.get("NVIDIA_API_KEY"):
        source = "environment variable / .env"
    elif generator._load_saved_api_key():
        source = f"saved config ({generator.CONFIG_PATH})"
    else:
        console.print("[error]Not logged in.[/error] Run `sift login`.")
        raise typer.Exit(code=1)
    console.print(f"[success]Logged in[/success] (key from {source}).")
    console.print(f"[dim]Database: {db.get_database_url()} (from {_db_url_source()})[/dim]")


def _db_url_source() -> str:
    if os.environ.get("DATABASE_URL"):
        return "environment variable / .env"
    if db._load_saved_database_url():
        return f"saved config ({generator.CONFIG_PATH})"
    return "hardcoded default"


@app.command(name="db-url")
def db_url(
    url: Optional[str] = typer.Argument(
        None, help="New DATABASE_URL to save (omit to show the current one)"
    ),
    clear: bool = typer.Option(False, "--clear", help="Remove the saved DATABASE_URL"),
) -> None:
    """Show, set, or clear the persisted DATABASE_URL (~/.sift_config.json)."""
    if clear:
        db.clear_database_url()
        console.print("[success]Cleared saved DATABASE_URL.[/success]")
        return
    if url:
        db.save_database_url(url)
        console.print(f"[success]DATABASE_URL saved.[/success] ({generator.CONFIG_PATH})")
        return
    console.print(f"{db.get_database_url()}  [dim](from {_db_url_source()})[/dim]")


@app.command()
def index(
    repo_path: Path = typer.Argument(..., help="Path to the repo to index"),
    name: Optional[str] = typer.Option(
        None, "--name", help="Repo name (defaults to the directory name)"
    ),
    url: Optional[str] = typer.Option(None, "--url", help="Repo URL, if any"),
    force: bool = typer.Option(
        False, "--force", help="Bypass incremental diffing; re-index every file"
    ),
) -> None:
    """Ingest, chunk, store, and embed a repo's source files.

    Incremental by default: if the repo was indexed before, only files
    changed/added/deleted since the last indexed commit are touched.
    Use --force to re-index everything from scratch.
    """
    repo_path = repo_path.resolve()
    if not repo_path.is_dir():
        console.print(f"[error]Not a directory: {repo_path}[/error]")
        raise typer.Exit(code=1)
    try:
        _run_index(repo_path, name or repo_path.name, url=url, force=force)
    except Exception as exc:  # noqa: BLE001 - surface any failure cleanly, not a raw traceback
        console.print(f"[error]Error: {exc}[/error]")
        raise typer.Exit(code=1)


def _run_index(
    repo_path: Path, repo_name: str, url: Optional[str] = None, force: bool = False
) -> None:
    conn = db.get_connection()
    try:
        existing_repo_id = db.get_repo_id(conn, repo_name)
        last_sha = None
        if existing_repo_id is not None and not force:
            last_sha = db.get_last_indexed_sha(conn, existing_repo_id)
    finally:
        conn.close()

    if last_sha is not None:
        changed_or_added, deleted = ingest.get_changed_or_deleted_files(
            repo_path, last_sha
        )
        total_files = len(changed_or_added) + len(deleted)
        mode_note = f"incremental since {last_sha[:8]}"
    else:
        total_files = len(list(ingest.walk_repo(repo_path)))
        mode_note = "full re-index" if force else "full index (first run)"

    progress = Progress(
        SpinnerColumn(style="accent"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(complete_style="accent", finished_style="success"),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )

    with progress:
        ingest_task = progress.add_task(f"Ingesting files ({mode_note})", total=total_files)

        def on_file(_file_path: Path) -> None:
            progress.update(ingest_task, advance=1)

        repo_id, total_chunks, skipped = ingest.ingest_repo(
            repo_path, repo_name, repo_url=url, on_file=on_file, force=force
        )

        conn = db.get_connection()
        try:
            pending = db.count_chunks_missing_embedding(conn, repo_id)
        finally:
            conn.close()

        embed_task = progress.add_task("Embedding chunks", total=pending)

        def on_batch(n: int) -> None:
            progress.update(embed_task, advance=n)

        embedded = embedder.embed_chunks(repo_id, on_batch=on_batch)

    console.print(
        f"[success]Indexed[/success] {repo_name} ({mode_note}): {total_files} files touched, "
        f"{total_chunks} chunks stored, {embedded} chunks embedded."
    )
    if skipped:
        skip_summary = ", ".join(f"{count} {reason}" for reason, count in skipped.items())
        console.print(f"[warning]Skipped:[/warning] {skip_summary}")


def _find_flush_boundary(text: str, start: int) -> int:
    """How far into text[start:] is safe to permanently commit to
    scrollback right now, during streaming.

    "Safe" means: not in the middle of an unclosed ``` fence (parsing a
    half-open code block as Markdown renders garbage), and at a
    paragraph break (blank line) so a still-growing sentence isn't
    printed half-finished. Returns start if nothing new qualifies yet.
    """
    region = text[start:]
    fence_positions = [i for i in range(len(region)) if region.startswith("```", i)]
    if len(fence_positions) % 2 == 1:
        # Odd count -> the last fence marker opens a block that hasn't
        # closed yet. Only text before that fence is flushable at all.
        region = region[: fence_positions[-1]]
    break_at = region.rfind("\n\n")
    if break_at == -1:
        return start
    return start + break_at + 2


_FOLLOWUP_MAX_WORDS = 6
_REFERENTIAL_WORDS = {"it", "this", "that", "them", "they", "these", "those"}
_BARE_CONTINUATIONS = {"explain", "elaborate", "continue", "more", "expand"}


def _is_followup(query: str) -> bool:
    """A short turn that refers back to the current topic rather than
    naming a new one ("explain it deeply", "how does it work?", "more").
    Such turns carry almost no keywords of their own, so re-running
    retrieval on them drifts to whatever generic docs rank highest for
    the vague wording — the caller reuses the previous turn's sources
    instead. A referential pronoun points at the prior topic by
    definition, so reusing those sources is exactly right.

    Deliberately NOT keyed on question words like "how"/"why": a real
    new question ("How is the automix feature implemented?") starts that
    way too. Only an explicit pronoun, or a bare 1-2 word continuation
    command, counts."""
    words = [w.strip(".,!?;:'\"") for w in query.lower().split()]
    if not words or len(words) > _FOLLOWUP_MAX_WORDS:
        return False
    if _REFERENTIAL_WORDS.intersection(words):
        return True
    return len(words) <= 2 and words[0] in _BARE_CONTINUATIONS


def _ask_and_render(query: str, repo_id: int, k: int) -> list[dict]:
    """Retrieve + generate + render an answer. Returns the source chunks
    (numbered as displayed), for callers that want to support /show."""
    results = retriever.hybrid_search(query, repo_id, k=k)

    with console.status("Generating answer..."):
        answer = generator.generate_answer(query, results)

    console.print(
        Panel(Markdown(answer), title="Answer", border_style="accent", box=ROUNDED)
    )
    _render_sources_table(results)
    return results


def _build_sources_tree(results: list[dict]) -> Tree:
    """One branch per file (in first-appearance order), chunks as leaves
    underneath. #-numbering matches the flat retrieval order so /show
    <n> still works regardless of grouping."""
    tree = Tree(f"[muted]Sources ({len(results)})[/muted]", guide_style="muted")

    file_branches: dict[str, "Tree"] = {}
    for i, row in enumerate(results, start=1):
        file_path = row["file_path"]
        branch = file_branches.get(file_path)
        if branch is None:
            branch = tree.add(f"[bold]{file_path}[/bold]")
            file_branches[file_path] = branch

        name_bits = " / ".join(
            b for b in (row["class_name"], row["function_name"]) if b
        )
        name_part = f"  [warning]{name_bits}[/warning]" if name_bits else ""
        branch.add(
            f"[accent]#{i}[/accent]  lines {row['start_line']}-{row['end_line']}"
            f"{name_part}  [muted]rrf={row['rrf_score']:.4f}[/muted]"
        )
    return tree


def _render_sources_table(results: list[dict]) -> None:
    console.print(_build_sources_tree(results))


def _resolve_repo_id(repo: str) -> Optional[int]:
    conn = db.get_connection()
    try:
        return db.get_repo_id(conn, repo)
    finally:
        conn.close()


@app.command()
def ask(
    query: str = typer.Argument(..., help="Search query"),
    repo: str = typer.Option(..., "--repo", help="Repo name (as passed to `sift index --name`)"),
    k: Optional[int] = typer.Option(
        None, "-k", help="Number of sources to retrieve (omit for dynamic score-based cutoff)"
    ),
) -> None:
    """Ask a question about the indexed repo; retrieval + grounded answer."""
    if not query.strip():
        console.print("[error]Query cannot be empty.[/error]")
        raise typer.Exit(code=1)
    if k is not None and k < 1:
        console.print("[error]-k must be a positive integer.[/error]")
        raise typer.Exit(code=1)

    try:
        repo_id = _resolve_repo_id(repo)
        if repo_id is None:
            console.print(f"[error]No repo named '{repo}'. Run `sift index` first.[/error]")
            raise typer.Exit(code=1)
        _ask_and_render(query, repo_id, k)
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any failure cleanly, not a raw traceback
        console.print(f"[error]Error: {exc}[/error]")
        raise typer.Exit(code=1)


def _fetch_chat_like_models() -> tuple[list[str], int]:
    """Fetch NVIDIA NIM's model catalog via /v1/models, heuristically
    filtered to likely chat-capable models.

    NIM's OpenAI-compatible API exposes the standard `GET /v1/models`
    endpoint (client.models.list()), which is the live source of truth
    for available models — there's no separate docs page to hardcode
    against. The response has no "type" field distinguishing chat from
    embedding/rerank/etc models, so this filters heuristically by name.
    Returns (chat_like_ids, total_count).
    """
    all_ids = generator.list_models()
    exclude_markers = ("embed", "rerank", "guard", "moderation", "safety")
    chat_like = [m for m in all_ids if not any(x in m.lower() for x in exclude_markers)]
    return chat_like, len(all_ids)


class _SiftCompleter(Completer):
    """Contextual completer, active only when the line starts with '/'
    (never fires on plain-English questions): model ids after
    '/model ', repo names after '/repo ', else the command names
    themselves."""

    def __init__(self, commands: list[str], repo_names: list[str], get_model_ids):
        self._commands = commands
        self._repo_names = repo_names
        self._get_model_ids = get_model_ids

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor

        if not text.startswith("/"):
            return

        if text.startswith("/model "):
            prefix = text[len("/model ") :]
            for model_id in self._get_model_ids():
                if prefix.lower() in model_id.lower():
                    yield Completion(model_id, start_position=-len(prefix), display=model_id)
            return

        if text.startswith("/repo "):
            prefix = text[len("/repo ") :]
            for name in self._repo_names:
                if prefix.lower() in name.lower():
                    yield Completion(name, start_position=-len(prefix))
            return

        if " " not in text:
            for candidate in self._commands:
                if candidate.lower().startswith(text.lower()):
                    yield Completion(candidate, start_position=-len(text))


class SiftREPL:
    """Chat-style REPL. Conversation output prints to the terminal's
    normal scrollback buffer (rich Console/Live) — never a full-screen
    alt-screen app. Each input turn runs a small `full_screen=False`
    prompt_toolkit Application: it redraws only its own few rows in
    place (a real bordered Frame + hint line) via relative cursor
    movement, rather than claiming the whole screen. Since history
    stays as plain printed text above it and mouse is never captured,
    native terminal scroll and text selection/copy always work — the
    same technique tools like Claude Code's CLI use.
    """

    def __init__(self) -> None:
        self.active_repo: Optional[str] = None
        self.active_repo_id: Optional[int] = None
        self.conversation_history: list[dict] = []
        self.last_results: list[dict] = []
        self.k: Optional[int] = None  # None = dynamic score-based cutoff
        self.model_ids: list[str] = []
        self.model_ids_total = 0
        threading.Thread(target=self._prefetch_models, daemon=True).start()

        conn = db.get_connection()
        try:
            repo_names = db.list_repo_names(conn)
        finally:
            conn.close()

        saved_repo = db.load_saved_active_repo()
        if saved_repo and saved_repo in repo_names:
            repo_id = _resolve_repo_id(saved_repo)
            if repo_id is not None:
                self.active_repo, self.active_repo_id = saved_repo, repo_id

        REPL_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.history = FileHistory(str(REPL_HISTORY_FILE))
        self.completer = ThreadedCompleter(
            _SiftCompleter(REPL_SLASH_COMMANDS, repo_names, lambda: self.model_ids)
        )

    def _prompt_for_input(self, prompt_label: str) -> Optional[str]:
        """Run one small non-full-screen Application for a single input
        turn. Returns the submitted text, or None on Ctrl-C/Ctrl-D.

        The bordered box is only shown while actively typing. On
        submit, the layout swaps to a plain (borderless) line and gets
        one more render before the app exits, so what's left behind in
        real scrollback is just "› text", not a boxed remnant.
        """
        console.print()
        from prompt_toolkit.application import get_app

        state: dict = {"text": None, "done": False}
        is_editing = Condition(lambda: not state["done"])

        def _accept(buffer) -> bool:
            import asyncio

            state["text"] = buffer.text
            state["done"] = True
            app = get_app()
            app.invalidate()
            asyncio.get_running_loop().call_soon(app.exit)
            return False

        input_area = TextArea(
            height=1,
            multiline=False,
            wrap_lines=False,
            prompt=[("class:prompt", prompt_label)],
            completer=self.completer,
            complete_while_typing=True,
            history=self.history,
            accept_handler=_accept,
            style="class:input-text",
        )

        def _plain_line():
            text = state["text"] or ""
            return [("class:prompt", prompt_label), ("class:input-text", text)]

        hint_window = Window(
            height=1, content=FormattedTextControl(text=self._render_hint), style=f"fg:{MUTED}"
        )
        body = HSplit(
            [
                ConditionalContainer(
                    Frame(input_area, style=f"fg:{ACCENT}"), filter=is_editing
                ),
                ConditionalContainer(
                    Window(content=FormattedTextControl(_plain_line)),
                    filter=~is_editing,
                ),
                ConditionalContainer(hint_window, filter=is_editing),
            ]
        )
        root = FloatContainer(
            content=body,
            floats=[Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=8))],
        )

        kb = KeyBindings()

        @kb.add("c-c")
        @kb.add("c-d")
        def _exit(event) -> None:
            state["text"] = None
            event.app.exit()

        turn_app: Application = Application(
            layout=Layout(root, focused_element=input_area),
            key_bindings=kb,
            style=INPUT_STYLE,
            full_screen=False,
            mouse_support=False,
        )
        turn_app.run()
        return state["text"]

    def _render_hint(self):
        repo = self.active_repo or "no repo"
        model = generator.CHAT_MODEL
        k_display = "auto" if self.k is None else str(self.k)
        return f" /help for commands  ·  {repo} · {model} · k={k_display} "

    def _prefetch_models(self) -> None:
        """Fetch the NIM model catalog once in the background so the
        inline /model completion dropdown has data as soon as the user
        starts typing."""
        try:
            chat_like, total = _fetch_chat_like_models()
        except Exception:
            return
        self.model_ids = chat_like
        self.model_ids_total = total

    def _prompt_label(self) -> str:
        return f"({self.active_repo}) › " if self.active_repo else "› "

    def _handle_index_command(self, arg: str) -> None:
        import shlex

        try:
            parts = shlex.split(arg)
        except ValueError as exc:
            console.print(f"[error]Couldn't parse arguments: {exc}[/error]")
            return

        force = "--force" in parts
        parts = [p for p in parts if p != "--force"]

        if not parts:
            console.print("[error]Usage: /index <path> [name] [--force][/error]")
            return

        repo_path = Path(parts[0]).expanduser().resolve()
        if not repo_path.is_dir():
            console.print(f"[error]Not a directory: {repo_path}[/error]")
            return
        repo_name = parts[1] if len(parts) > 1 else repo_path.name

        _run_index(repo_path, repo_name, force=force)

        repo_id = _resolve_repo_id(repo_name)
        if repo_id is not None:
            self.active_repo, self.active_repo_id = repo_name, repo_id
            self.conversation_history = []
            db.save_active_repo(repo_name)

    def _handle_repo_command(self, arg: str) -> None:
        if not arg:
            console.print(f"Active repo: {self.active_repo or '[none set]'}")
            return
        repo_id = _resolve_repo_id(arg)
        if repo_id is None:
            console.print(f"[error]No repo named '{arg}'. Run `sift index` first.[/error]")
            return
        self.active_repo, self.active_repo_id = arg, repo_id
        self.conversation_history = []
        db.save_active_repo(arg)
        console.print(f"[success]Switched to repo '{arg}'.[/success]")

    def _handle_model_command(self, arg: str) -> None:
        if not arg:
            loaded = f"{len(self.model_ids)} of {self.model_ids_total}" if self.model_ids else "loading…"
            console.print(
                f"[dim]Current model: {generator.CHAT_MODEL}. Type /model <name> — "
                f"matches ({loaded}) appear as you type. Selection is saved as your default.[/dim]"
            )
            return
        generator.CHAT_MODEL = arg
        generator.save_chat_model(arg)
        console.print(f"[success]Chat model set to '{arg}' (saved as default for new sessions).[/success]")

    def _handle_login_command(self, arg: str) -> None:
        api_key = arg.strip() or typer.prompt("NVIDIA API key", hide_input=True).strip()
        if not api_key:
            console.print("[error]Empty API key, not saved.[/error]")
            return
        generator.save_api_key(api_key)
        console.print(f"[success]Logged in.[/success] Key saved to {generator.CONFIG_PATH}")

    def _handle_logout_command(self) -> None:
        generator.clear_api_key()
        console.print("[success]Logged out.[/success] Saved API key removed.")

    def _handle_whoami_command(self) -> None:
        if os.environ.get("NVIDIA_API_KEY"):
            source = "environment variable / .env"
        elif generator._load_saved_api_key():
            source = f"saved config ({generator.CONFIG_PATH})"
        else:
            console.print("[error]Not logged in.[/error] Use /login.")
            return
        console.print(f"[success]Logged in[/success] (key from {source}).")
        console.print(f"[dim]Database: {db.get_database_url()} (from {_db_url_source()})[/dim]")

    def _handle_db_url_command(self, arg: str) -> None:
        if arg == "clear":
            db.clear_database_url()
            console.print("[success]Cleared saved DATABASE_URL.[/success]")
            return
        if arg:
            db.save_database_url(arg)
            console.print(f"[success]DATABASE_URL saved.[/success] ({generator.CONFIG_PATH})")
            return
        console.print(f"{db.get_database_url()}  [dim](from {_db_url_source()})[/dim]")

    def _handle_show_command(self, arg: str) -> None:
        if not arg.isdigit() or not self.last_results:
            console.print("[error]Usage: /show <source number> (ask a question first)[/error]")
            return
        idx = int(arg) - 1
        if not (0 <= idx < len(self.last_results)):
            console.print("[error]No such source.[/error]")
            return
        chunk = self.last_results[idx]
        syntax = Syntax(
            chunk["content"],
            chunk.get("language") or "text",
            theme="monokai",
            line_numbers=True,
            start_line=chunk["start_line"],
        )
        console.print(Panel(syntax, title=chunk["file_path"], border_style="accent", box=ROUNDED))

    def _handle_k_command(self, arg: str) -> None:
        if not arg:
            current = "auto (dynamic score cutoff)" if self.k is None else str(self.k)
            console.print(f"[dim]Current -k (sources retrieved per question): {current}[/dim]")
            return
        if arg.lower() == "auto":
            self.k = None
            console.print("[success]k set to auto (dynamic score cutoff).[/success]")
            return
        if not arg.isdigit() or int(arg) < 1:
            console.print("[error]Usage: /k <positive integer> or /k auto[/error]")
            return
        self.k = int(arg)
        console.print(f"[success]k set to {self.k}.[/success]")

    def _ask(self, query: str) -> None:
        # A short referential follow-up ("explain it deeply") reuses the
        # current topic's sources instead of re-searching on near-empty
        # keywords, which otherwise drifts to unrelated docs.
        followup = bool(self.last_results and _is_followup(query))
        if followup:
            results = self.last_results
        else:
            results = retriever.hybrid_search(query, self.active_repo_id, k=self.k)

        # Only feed prior turns as context on a follow-up. A fresh,
        # standalone question must be answered purely from its own
        # retrieved excerpts -- otherwise the previous answer bleeds in
        # (observed: an API-server watch question answered with the prior
        # turn's kube-proxy iptables text). Follow-ups genuinely need the
        # history; unrelated consecutive questions are poisoned by it.
        history = self.conversation_history if followup else None

        # Real streaming, without either failure mode hit before:
        # completed paragraphs/code-fences get printed permanently to
        # scrollback (console.print while Live is active renders above
        # the live region — a Rich-supported pattern) the instant
        # they're safe to commit (_find_flush_boundary), and are never
        # touched again. Only the still-in-progress tail lives inside
        # Live, so its renderable height stays bounded to "current
        # paragraph" instead of "the whole growing answer" — that
        # bound is exactly what prevents Live from exceeding terminal
        # height and duplicating frames into scrollback. It also means
        # each Markdown parse is O(current tail), not O(everything so
        # far), so total work stays roughly linear in answer length
        # instead of quadratic.
        RENDER_INTERVAL = 1 / 12
        full_text = ""
        flushed_len = 0
        last_render = 0.0

        console.print("[brand]sift[/brand]")
        with Live(console=console, refresh_per_second=12) as live:
            for delta in generator.generate_answer_stream(
                query, results, history=history
            ):
                full_text += delta

                boundary = _find_flush_boundary(full_text, flushed_len)
                if boundary > flushed_len:
                    # console.print while Live is active is a supported
                    # Rich pattern: it suspends the live region, prints
                    # permanently above it, then resumes -- no manual
                    # clearing needed.
                    console.print(Markdown(full_text[flushed_len:boundary]), end="")
                    flushed_len = boundary

                now = time.monotonic()
                if now - last_render >= RENDER_INTERVAL:
                    live.update(Markdown(full_text[flushed_len:]))
                    last_render = now

            live.update(Markdown(full_text[flushed_len:]) if full_text[flushed_len:] else "")

        _render_sources_table(results)

        self.last_results = results
        self.conversation_history.append({"role": "user", "content": query})
        self.conversation_history.append({"role": "assistant", "content": full_text})
        self.conversation_history = self.conversation_history[-(MAX_CONVERSATION_TURNS * 2) :]

    def run(self) -> None:
        console.print("[brand]sift[/brand] — code RAG. Type /help for commands.")

        while True:
            text = self._prompt_for_input(self._prompt_label())
            if text is None:
                console.print()
                break
            text = text.strip()

            if not text:
                continue
            console.print()
            if text in ("/exit", "/quit", "q"):
                break
            if text == "/help":
                console.print(REPL_HELP)
                continue
            if text in ("/clear", "/reset"):
                self.conversation_history = []
                console.print("[success]Conversation memory cleared.[/success]")
                continue

            # Every other branch below can hit the DB or a network call
            # (index/repo/login/db-url/ask) -- one try/except around all
            # of them keeps a transient failure (bad DB URL, NIM outage,
            # a typo'd path) from crashing the whole REPL instead of
            # just failing that one command.
            try:
                if text.startswith("/index"):
                    self._handle_index_command(text[len("/index") :].strip())
                elif text.startswith("/repo"):
                    self._handle_repo_command(text[len("/repo") :].strip())
                elif text.startswith("/model"):
                    self._handle_model_command(text[len("/model") :].strip())
                elif text.startswith("/show"):
                    self._handle_show_command(text[len("/show") :].strip())
                elif text.startswith("/k"):
                    self._handle_k_command(text[len("/k") :].strip())
                elif text.startswith("/login"):
                    self._handle_login_command(text[len("/login") :].strip())
                elif text.startswith("/logout"):
                    self._handle_logout_command()
                elif text.startswith("/whoami"):
                    self._handle_whoami_command()
                elif text.startswith("/db-url"):
                    self._handle_db_url_command(text[len("/db-url") :].strip())
                elif text.startswith("/"):
                    console.print(f"[error]Unknown command '{text}'. Type /help.[/error]")
                elif self.active_repo_id is None:
                    console.print("[error]No repo selected. Use /repo <name> first.[/error]")
                else:
                    self._ask(text)
            except Exception as exc:  # noqa: BLE001 - surface any failure, keep REPL alive
                console.print(f"[error]Error: {exc}[/error]")


SIFT_LOGO_LINES = [
    r" ███████╗██╗███████╗████████╗",
    r" ██╔════╝██║██╔════╝╚══██╔══╝",
    r" ███████╗██║█████╗     ██║   ",
    r" ╚════██║██║██╔══╝     ██║   ",
    r" ███████║██║██║        ██║   ",
    r" ╚══════╝╚═╝╚═╝        ╚═╝   ",
]


def _play_startup_animation() -> None:
    """Small ASCII intro before dropping into the REPL.

    Uses rich.live.Live (transient=True), which repaints via cursor
    movement rather than repeated clear-screen + reprint — the robust
    way to animate in a terminal. transient=True means the whole intro
    is wiped from scrollback once it exits, leaving nothing behind.
    """
    tagline = "code RAG, indexed and ready"

    def frame(logo_lines: int, tagline_chars: int) -> str:
        lines = [f"[brand]{line}[/brand]" for line in SIFT_LOGO_LINES[:logo_lines]]
        if tagline_chars:
            lines.append(f"\n [dim]{tagline[:tagline_chars]}[/dim]")
        return "\n".join(lines)

    with Live(console=console, transient=True, refresh_per_second=30) as live:
        for i in range(1, len(SIFT_LOGO_LINES) + 1):
            live.update(frame(i, 0))
            time.sleep(0.06)
        for i in range(1, len(tagline) + 1):
            live.update(frame(len(SIFT_LOGO_LINES), i))
            time.sleep(0.02)
        time.sleep(0.25)


def repl() -> None:
    """Launch the chat-style REPL."""
    _play_startup_animation()
    try:
        session = SiftREPL()
    except Exception as exc:  # noqa: BLE001 - e.g. can't reach Postgres at startup
        console.print(f"[error]Couldn't start: {exc}[/error]")
        raise typer.Exit(code=1)
    session.run()


if __name__ == "__main__":
    app()
