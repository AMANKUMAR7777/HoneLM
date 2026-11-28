"""Multi-session Terminal UI (TUI) for HoneLM built with Textual & Rich."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Markdown,
    Select,
    Static,
    TextArea,
)

from honelm.calibrator import HoneConfig, HoneResult
from honelm.client import OllamaClient
from honelm.engine import HoneEngine

SessionMode = Literal["hone", "baseline", "compare"]

MODE_LABELS: dict[SessionMode, str] = {
    "hone": "HONELM VERIFIED",
    "baseline": "BASELINE 1-PASS",
    "compare": "A/B COMPARE",
}

MODE_SHORT: dict[SessionMode, str] = {
    "hone": "HONE",
    "baseline": "BASE",
    "compare": "CMP",
}

MODE_ORDER: list[SessionMode] = ["hone", "baseline", "compare"]


@dataclass
class ChatEntry:
    """Single rendered turn inside a chat session."""

    role: Literal["user", "assistant", "compare", "system", "error"]
    text: str
    result: HoneResult | None = None
    baseline_result: HoneResult | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


@dataclass
class ChatSession:
    """Independent live chat session with its own model, mode, context, and history."""

    session_id: str
    title: str
    model: str
    mode: SessionMode = "hone"
    context: str | None = None
    entries: list[ChatEntry] = field(default_factory=list)
    busy: bool = False

    def history_for_llm(self) -> list[dict[str, str]]:
        """Build clean user/assistant turn history for multi-turn inference."""
        turns: list[dict[str, str]] = []
        for entry in self.entries:
            if entry.role == "user":
                turns.append({"role": "user", "content": entry.text})
            elif entry.role in ("assistant", "compare"):
                turns.append({"role": "assistant", "content": entry.text})
        return turns

    @property
    def turn_count(self) -> int:
        return sum(1 for e in self.entries if e.role == "user")


# ---------------------------------------------------------------------------
# Modal Screens
# ---------------------------------------------------------------------------
class NewSessionModal(ModalScreen[tuple[str, SessionMode] | None]):
    """Modal dialog to spawn a new chat session or switch model/mode."""

    CSS = """
    NewSessionModal {
        align: center middle;
    }
    #modal-box {
        width: 64;
        height: auto;
        background: $surface;
        border: tall $primary;
        padding: 1 2;
    }
    #modal-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    .field-label {
        margin-top: 1;
        color: $text-muted;
    }
    #modal-actions {
        margin-top: 1;
        height: 3;
        align: right middle;
    }
    #modal-actions Button {
        margin-left: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        *,
        heading: str,
        models: list[str],
        default_model: str,
        default_mode: SessionMode = "hone",
    ) -> None:
        super().__init__()
        self.heading = heading
        self.models = models or [default_model]
        self.default_model = default_model
        self.default_mode = default_mode

    def compose(self) -> ComposeResult:
        opts = [(m, m) for m in dict.fromkeys([self.default_model, *self.models])]
        mode_opts: list[tuple[str, SessionMode]] = [
            ("HoneLM Verified (cut errors & hallucinations)", "hone"),
            ("Baseline (1-pass greedy)", "baseline"),
            ("A/B Compare (Baseline vs HoneLM side-by-side)", "compare"),
        ]
        with Vertical(id="modal-box"):
            yield Label(self.heading, id="modal-title")
            yield Label("Select installed Ollama model:", classes="field-label")
            yield Select(opts, value=self.default_model, id="model-select")
            yield Label("Or enter custom model tag (optional):", classes="field-label")
            yield Input(placeholder="e.g. qwen2.5:0.5b, gemma3:1b, llama3.2:1b", id="custom-model")
            yield Label("Session mode:", classes="field-label")
            yield Select(mode_opts, value=self.default_mode, id="mode-select")
            with Horizontal(id="modal-actions"):
                yield Button("Cancel", variant="default", id="btn-cancel")
                yield Button("Confirm", variant="primary", id="btn-confirm")

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-confirm")
    def _on_confirm(self) -> None:
        custom = self.query_one("#custom-model", Input).value.strip()
        selected = self.query_one("#model-select", Select).value
        mode_val = self.query_one("#mode-select", Select).value
        model_name = custom or (str(selected) if selected != Select.BLANK else self.default_model)
        mode: SessionMode = mode_val if mode_val in MODE_ORDER else self.default_mode  # type: ignore[assignment]
        self.dismiss((model_name, mode))


class ContextModal(ModalScreen[str | None]):
    """Modal dialog to attach, edit, or clear Grounded QA context."""

    CSS = """
    ContextModal {
        align: center middle;
    }
    #ctx-box {
        width: 78;
        height: 24;
        background: $surface;
        border: tall $accent;
        padding: 1 2;
    }
    #ctx-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    #ctx-area {
        height: 1fr;
        border: solid $panel;
    }
    #ctx-actions {
        margin-top: 1;
        height: 3;
        align: right middle;
    }
    #ctx-actions Button {
        margin-left: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, current_context: str | None) -> None:
        super().__init__()
        self.current_context = current_context or ""

    def compose(self) -> ComposeResult:
        with Vertical(id="ctx-box"):
            yield Label("Grounding Context (for Grounded QA / RAG verification)", id="ctx-title")
            yield TextArea(self.current_context, id="ctx-area")
            with Horizontal(id="ctx-actions"):
                yield Button("Clear Context", variant="warning", id="ctx-clear")
                yield Button("Cancel", variant="default", id="ctx-cancel")
                yield Button("Attach Context", variant="primary", id="ctx-save")

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#ctx-cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#ctx-clear")
    def _clear(self) -> None:
        self.dismiss("")

    @on(Button.Pressed, "#ctx-save")
    def _save(self) -> None:
        self.dismiss(self.query_one("#ctx-area", TextArea).text.strip())


class HelpModal(ModalScreen[None]):
    """Help modal listing keyboard shortcuts and slash commands."""

    CSS = """
    HelpModal {
        align: center middle;
    }
    #help-box {
        width: 74;
        height: auto;
        max-height: 28;
        background: $surface;
        border: tall $primary;
        padding: 1 2;
    }
    """

    BINDINGS = [Binding("escape", "close", "Close"), Binding("enter", "close", "Close")]

    def compose(self) -> ComposeResult:
        md = """
# HoneLM TUI — Shortcuts & Commands

### Keyboard Shortcuts
- **Ctrl+N** — New chat session (choose model & mode)
- **Ctrl+O** — Switch model / mode on active session
- **Ctrl+M** — Cycle mode (`HoneLM` → `Baseline` → `A/B Compare`)
- **Ctrl+G** — Attach / edit Grounding Context for RAG QA
- **Ctrl+B** — Toggle Sessions sidebar
- **Ctrl+I** — Toggle Verification Inspector panel
- **Ctrl+W** — Close active session
- **Ctrl+Tab** / **Ctrl+Shift+Tab** — Next / Previous session
- **F1** — Toggle this help screen

### Slash Commands
- `/new [model]` — Open a new concurrent chat session
- `/model <name>` — Change current session's model
- `/models` — List available local Ollama models
- `/mode hone|baseline|compare` — Set current session mode
- `/compare <prompt>` — Run side-by-side Baseline vs HoneLM on one prompt
- `/context <text>` or `/context clear` — Set or clear grounding passage
- `/rename <title>` — Rename the current session
- `/export` — Save active session transcript to `./exports/`
- `/clear` — Clear current session's chat history
"""
        with Vertical(id="help-box"):
            yield Markdown(md)
            yield Button("Close (Esc)", variant="primary", id="help-close")

    def action_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#help-close")
    def _close(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Sidebar Session Item Widget
# ---------------------------------------------------------------------------
class SessionListItem(ListItem):
    """Sidebar row representing one concurrent chat session."""

    def __init__(self, session: ChatSession, is_active: bool) -> None:
        super().__init__()
        self.session_id = session.session_id
        self.session = session
        self.is_active = is_active

    def compose(self) -> ComposeResult:
        dot = "[bold yellow]●[/]" if self.session.busy else ("[bold green]◆[/]" if self.is_active else "[dim]○[/]")
        mode_tag = MODE_SHORT[self.session.mode]
        ctx_badge = " 📎" if self.session.context else ""
        title = self.session.title[:22] + ("…" if len(self.session.title) > 22 else "")
        yield Static(
            f"{dot} [bold]{title}[/]{ctx_badge}\n"
            f"   [dim]{self.session.model}[/] · [cyan]{mode_tag}[/] · [dim]{self.session.turn_count}t[/]",
            classes="session-row-text",
        )


# ---------------------------------------------------------------------------
# Main HoneLM Multi-Session TUI Application
# ---------------------------------------------------------------------------
class HoneTUI(App[None]):
    """Multi-session Terminal UI for small-LLM verification & chat."""

    TITLE = "HoneLM"
    SUB_TITLE = "Verification-First Multi-Session LLM Terminal"

    CSS = """
    Screen {
        background: $background;
    }

    #status-strip {
        height: 1;
        background: $panel;
        color: $text;
        padding: 0 2;
    }

    #workspace {
        height: 1fr;
    }

    #sidebar {
        width: 32;
        background: $surface;
        border-right: solid $panel;
        padding: 0 1;
    }

    #sidebar-header {
        height: 3;
        align: left middle;
        padding: 0 1;
    }

    #sidebar-title {
        width: 1fr;
        text-style: bold;
        color: $accent;
    }

    #btn-new-session {
        min-width: 8;
        height: 1;
    }

    #session-list {
        height: 1fr;
        background: transparent;
        border: none;
    }

    #session-list > ListItem {
        padding: 0 1;
        margin-bottom: 1;
    }

    #session-list > ListItem.--highlight {
        background: $primary 20%;
    }

    #sidebar-actions {
        height: auto;
        padding: 1 0;
        border-top: solid $panel;
    }

    #sidebar-actions Button {
        width: 100%;
        margin-bottom: 1;
    }

    #chat-pane {
        width: 1fr;
        height: 1fr;
    }

    #chat-scroll {
        height: 1fr;
        padding: 1 2;
    }

    .msg-card {
        margin-bottom: 1;
        padding: 1 2;
    }

    .msg-user {
        background: $primary 12%;
        border-left: thick $primary;
    }

    .msg-assistant {
        background: $surface;
        border-left: thick $success;
    }

    .msg-abstained {
        background: $surface;
        border-left: thick $warning;
    }

    .msg-system {
        background: $panel;
        border-left: thick $accent;
    }

    .msg-error {
        background: $error 15%;
        border-left: thick $error;
    }

    .msg-header {
        color: $text-muted;
        margin-bottom: 1;
    }

    .msg-footer {
        margin-top: 1;
        padding-top: 1;
        border-top: solid $panel;
        color: $text-muted;
    }

    .compare-grid {
        height: auto;
        margin-bottom: 1;
    }

    .compare-col {
        width: 1fr;
        background: $surface;
        padding: 1 2;
        margin-right: 1;
    }

    .compare-base {
        border-left: thick $error;
    }

    .compare-hone {
        border-left: thick $success;
        margin-right: 0;
    }

    #context-banner {
        height: auto;
        background: $accent 15%;
        color: $accent;
        padding: 0 2;
        display: none;
    }

    #context-banner.visible {
        display: block;
    }

    #composer {
        height: auto;
        padding: 1 2;
        background: $surface;
        border-top: solid $panel;
        align: left middle;
    }

    #prompt-input {
        width: 1fr;
        margin-right: 1;
    }

    #btn-mode {
        min-width: 10;
        margin-right: 1;
    }

    #btn-send {
        min-width: 10;
    }

    #inspector {
        width: 34;
        background: $surface;
        border-left: solid $panel;
        padding: 1 2;
    }

    #inspector-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }

    .insp-section {
        margin-bottom: 1;
        padding-bottom: 1;
        border-bottom: solid $panel;
    }
    """

    BINDINGS = [
        Binding("ctrl+n", "new_session", "New Chat", show=True),
        Binding("ctrl+o", "switch_model", "Model", show=True),
        Binding("ctrl+m", "cycle_mode", "Mode", show=True),
        Binding("ctrl+g", "edit_context", "Context", show=True),
        Binding("ctrl+b", "toggle_sidebar", "Sidebar", show=True),
        Binding("ctrl+i", "toggle_inspector", "Inspector", show=True),
        Binding("ctrl+w", "close_session", "Close Tab", show=False),
        Binding("ctrl+tab", "next_session", "Next Chat", show=False),
        Binding("f1", "show_help", "Help", show=True),
        Binding("ctrl+q", "quit", "Quit", show=True),
    ]

    def __init__(
        self,
        *,
        initial_models: list[str] | None = None,
        base_url: str = "http://127.0.0.1:11434",
        initial_mode: SessionMode = "hone",
    ) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.probe_client = OllamaClient(model="llama3.2:1b", base_url=self.base_url)
        self.available_models: list[str] = []
        self.sessions: dict[str, ChatSession] = {}
        self.session_order: list[str] = []
        self.active_session_id: str = ""
        self._session_counter = 0

        models_to_open = initial_models or ["llama3.2:1b"]
        for idx, m in enumerate(models_to_open):
            sess = self._create_session_obj(model=m, mode=initial_mode, title=f"Chat {idx + 1}")
            self.sessions[sess.session_id] = sess
            self.session_order.append(sess.session_id)
        self.active_session_id = self.session_order[0]

    def _create_session_obj(
        self,
        *,
        model: str,
        mode: SessionMode = "hone",
        title: str | None = None,
    ) -> ChatSession:
        self._session_counter += 1
        sid = uuid.uuid4().hex[:8]
        sess_title = title or f"Chat {self._session_counter}"
        sess = ChatSession(session_id=sid, title=sess_title, model=model, mode=mode)
        sess.entries.append(
            ChatEntry(
                role="system",
                text=(
                    f"Started session **{sess_title}** on `{model}` in **{MODE_LABELS[mode]}** mode.\n\n"
                    "- Ask math, coding, factual, JSON, or RAG questions.\n"
                    "- Press `Ctrl+N` for another concurrent chat, `Ctrl+M` to switch `HoneLM / Baseline / Compare`, "
                    "or `Ctrl+G` to attach grounding context.\n"
                    "- Type `/help` for all slash commands."
                ),
            )
        )
        return sess

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("", id="status-strip")
        with Horizontal(id="workspace"):
            with Vertical(id="sidebar"):
                with Horizontal(id="sidebar-header"):
                    yield Label("SESSIONS", id="sidebar-title")
                    yield Button("+ New", id="btn-new-session", variant="primary")
                yield ListView(id="session-list")
                with Vertical(id="sidebar-actions"):
                    yield Button("Switch Model (Ctrl+O)", id="btn-side-model")
                    yield Button("Attach Context (Ctrl+G)", id="btn-side-ctx")
                    yield Button("Help / Commands (F1)", id="btn-side-help")
            with Vertical(id="chat-pane"):
                yield VerticalScroll(id="chat-scroll")
                yield Static("", id="context-banner")
                with Horizontal(id="composer"):
                    yield Input(
                        placeholder="Ask anything, or /help for commands (/new, /model, /compare, /context)...",
                        id="prompt-input",
                    )
                    yield Button("HONE", id="btn-mode", variant="success")
                    yield Button("Send", id="btn-send", variant="primary")
            with VerticalScroll(id="inspector"):
                yield Label("VERIFICATION INSPECTOR", id="inspector-title")
                yield Static("", id="inspector-body")
        yield Footer()

    def on_mount(self) -> None:
        self._refresh_ollama_models()
        self._render_all()
        self.query_one("#prompt-input", Input).focus()

    @work(thread=True)
    def _refresh_ollama_models(self) -> None:
        online = self.probe_client.health_check()
        models = self.probe_client.list_models() if online else []
        self.call_from_thread(self._on_models_loaded, online, models)

    def _on_models_loaded(self, online: bool, models: list[str]) -> None:
        self.available_models = models
        if not online:
            self.notify(
                f"Ollama not reachable at {self.base_url}. Run `ollama serve` to chat.",
                severity="warning",
                timeout=6,
            )
        self._render_status_strip()

    @property
    def active_session(self) -> ChatSession:
        return self.sessions[self.active_session_id]

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render_all(self) -> None:
        self._render_status_strip()
        self._render_sidebar()
        self._render_chat()
        self._render_inspector()
        self._render_composer_badges()

    def _render_status_strip(self) -> None:
        sess = self.active_session
        ollama_state = (
            f"[green]● Ollama Connected[/] ({len(self.available_models)} models)"
            if self.available_models
            else f"[yellow]○ Ollama Offline/Empty[/] ({self.base_url})"
        )
        busy_str = " · [bold yellow]⏳ Verifying...[/]" if sess.busy else ""
        strip = self.query_one("#status-strip", Static)
        strip.update(
            f"[bold]{sess.title}[/] │ Model: [cyan]{sess.model}[/] │ "
            f"Mode: [bold green]{MODE_LABELS[sess.mode]}[/] │ {ollama_state}{busy_str}"
        )

    def _render_composer_badges(self) -> None:
        sess = self.active_session
        btn = self.query_one("#btn-mode", Button)
        btn.label = MODE_SHORT[sess.mode]
        btn.variant = {"hone": "success", "baseline": "warning", "compare": "primary"}[sess.mode]

        banner = self.query_one("#context-banner", Static)
        if sess.context:
            preview = sess.context.replace("\n", " ")[:90]
            banner.update(f"📎 Grounding Context attached ({len(sess.context)} chars): \"{preview}...\"  [dim](Ctrl+G to edit)[/]")
            banner.add_class("visible")
        else:
            banner.remove_class("visible")

    def _render_sidebar(self) -> None:
        lv = self.query_one("#session-list", ListView)
        lv.clear()
        for sid in self.session_order:
            sess = self.sessions[sid]
            lv.append(SessionListItem(sess, is_active=(sid == self.active_session_id)))
        if self.active_session_id in self.session_order:
            lv.index = self.session_order.index(self.active_session_id)

    def _render_chat(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        scroll.remove_children()
        sess = self.active_session

        for entry in sess.entries:
            if entry.role == "user":
                card = Vertical(classes="msg-card msg-user")
                scroll.mount(card)
                card.mount(Static(f"[bold cyan]You[/] [dim]· {entry.timestamp}[/]", classes="msg-header"))
                card.mount(Markdown(entry.text))

            elif entry.role == "assistant":
                res = entry.result
                abstained = bool(res and res.abstained)
                cls = "msg-card msg-abstained" if abstained else "msg-card msg-assistant"
                card = Vertical(classes=cls)
                scroll.mount(card)
                if res:
                    badge = self._format_result_badge(res)
                    card.mount(Static(f"[bold green]HoneLM[/] ({sess.model}) · {badge} [dim]· {entry.timestamp}[/]", classes="msg-header"))
                else:
                    card.mount(Static(f"[bold yellow]Baseline[/] ({sess.model}) [dim]· {entry.timestamp}[/]", classes="msg-header"))
                card.mount(Markdown(entry.text))
                if res:
                    checks_txt = ", ".join(res.checks)
                    card.mount(
                        Static(
                            f"Route: [cyan]{res.task_type}[/] │ "
                            f"Calls: [bold]{res.llm_calls}[/] │ "
                            f"Tokens: [bold]{res.total_tokens}[/] │ "
                            f"Latency: [bold]{res.latency_ms:.0f} ms[/]\n"
                            f"[dim]Checks: {checks_txt}[/]",
                            classes="msg-footer",
                        )
                    )

            elif entry.role == "compare":
                b_res = entry.baseline_result
                h_res = entry.result
                row = Horizontal(classes="compare-grid")
                scroll.mount(row)

                left = Vertical(classes="compare-col compare-base")
                right = Vertical(classes="compare-col compare-hone")
                row.mount(left)
                row.mount(right)

                b_lat = f"{b_res.latency_ms:.0f} ms" if b_res else "-"
                b_tok = f"{b_res.total_tokens} tok" if b_res else "-"
                left.mount(Static(f"[bold red]BASELINE (1-Pass)[/] [dim]· {b_tok} · {b_lat}[/]", classes="msg-header"))
                left.mount(Markdown(b_res.answer if b_res else "(no response)"))

                h_badge = self._format_result_badge(h_res) if h_res else ""
                h_lat = f"{h_res.latency_ms:.0f} ms" if h_res else "-"
                h_tok = f"{h_res.total_tokens} tok" if h_res else "-"
                right.mount(Static(f"[bold green]HONELM VERIFIED[/] · {h_badge} [dim]· {h_tok} · {h_lat}[/]", classes="msg-header"))
                right.mount(Markdown(h_res.answer if h_res else "(no response)"))

            elif entry.role == "system":
                card = Vertical(classes="msg-card msg-system")
                scroll.mount(card)
                card.mount(Markdown(entry.text))

            elif entry.role == "error":
                card = Vertical(classes="msg-card msg-error")
                scroll.mount(card)
                card.mount(Static(f"[bold red]Error[/] [dim]· {entry.timestamp}[/]", classes="msg-header"))
                card.mount(Static(entry.text))

        if sess.busy:
            loading = Vertical(classes="msg-card msg-system")
            scroll.mount(loading)
            loading.mount(Static(f"[bold yellow]⏳ Running {MODE_LABELS[sess.mode]} on {sess.model}...[/]"))

        scroll.scroll_end(animate=False)

    def _render_inspector(self) -> None:
        sess = self.active_session
        body = self.query_one("#inspector-body", Static)

        verified_results = [e.result for e in sess.entries if e.result is not None]
        if not verified_results:
            body.update(
                "[dim]Send a message to inspect:\n"
                "• HoneScore confidence meter\n"
                "• Task router classification\n"
                "• Verification checks run\n"
                "• Abstention & grounding signals\n"
                "• Token & latency overhead[/]"
            )
            return

        last = verified_results[-1]
        pct = int(round(last.confidence * 100))
        filled = max(0, min(16, round(last.confidence * 16)))
        bar_color = "green" if pct >= 75 else ("yellow" if pct >= 50 else "red")
        bar = f"[{bar_color}]{'█' * filled}[/][dim]{'░' * (16 - filled)}[/]"

        avg_conf = sum(r.confidence for r in verified_results) / len(verified_results)
        abstained_cnt = sum(1 for r in verified_results if r.abstained)
        total_tok = sum(r.total_tokens for r in verified_results)
        checks_lines = "\n".join(f"  • {c}" for c in last.checks)

        body.update(
            f"[bold]Latest Turn[/]\n"
            f"HoneScore: {bar} [bold]{pct}%[/]\n"
            f"Route: [cyan]{last.task_type}[/]\n"
            f"Verified: {'[green]YES[/]' if last.verification_passed else '[yellow]NO[/]'}\n"
            f"Abstained: {'[yellow]YES (Anti-Hallucination)[/]' if last.abstained else '[dim]No[/]'}\n"
            f"Paths: {last.paths_sampled} │ Calls: {last.llm_calls}\n"
            f"Tokens: {last.total_tokens} │ {last.latency_ms:.0f} ms\n\n"
            f"[bold]Checks Executed[/]\n{checks_lines}\n\n"
            f"[bold]Session Totals ({sess.title})[/]\n"
            f"Turns: {sess.turn_count}\n"
            f"Avg Confidence: {avg_conf * 100:.1f}%\n"
            f"Traps Abstained: {abstained_cnt}\n"
            f"Total Tokens: {total_tok}"
        )

    @staticmethod
    def _format_result_badge(res: HoneResult) -> str:
        pct = int(round(res.confidence * 100))
        if res.abstained:
            return f"[bold yellow]🛡 ABSTAINED ({pct}%)[/]"
        if res.task_type == "baseline":
            return "[yellow]1-PASS[/]"
        color = "green" if pct >= 75 else ("yellow" if pct >= 50 else "red")
        return f"[bold {color}]✓ {pct}% HoneScore[/]"

    # ------------------------------------------------------------------
    # Actions & Events
    # ------------------------------------------------------------------
    @on(ListView.Selected, "#session-list")
    def _on_session_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, SessionListItem) and item.session_id != self.active_session_id:
            self.active_session_id = item.session_id
            self._render_all()
            self.query_one("#prompt-input", Input).focus()

    @on(Button.Pressed, "#btn-new-session")
    def action_new_session(self) -> None:
        def _after(choice: tuple[str, SessionMode] | None) -> None:
            if not choice:
                return
            model_name, mode = choice
            sess = self._create_session_obj(model=model_name, mode=mode)
            self.sessions[sess.session_id] = sess
            self.session_order.append(sess.session_id)
            self.active_session_id = sess.session_id
            self._render_all()
            self.query_one("#prompt-input", Input).focus()

        self.push_screen(
            NewSessionModal(
                heading="Create New Chat Session",
                models=self.available_models,
                default_model=self.active_session.model,
                default_mode=self.active_session.mode,
            ),
            _after,
        )

    @on(Button.Pressed, "#btn-side-model")
    def action_switch_model(self) -> None:
        def _after(choice: tuple[str, SessionMode] | None) -> None:
            if not choice:
                return
            model_name, mode = choice
            sess = self.active_session
            sess.model = model_name
            sess.mode = mode
            sess.entries.append(
                ChatEntry(role="system", text=f"Switched session to `{model_name}` (**{MODE_LABELS[mode]}**).")
            )
            self._render_all()
            self.query_one("#prompt-input", Input).focus()

        self.push_screen(
            NewSessionModal(
                heading=f"Configure {self.active_session.title}",
                models=self.available_models,
                default_model=self.active_session.model,
                default_mode=self.active_session.mode,
            ),
            _after,
        )

    @on(Button.Pressed, "#btn-mode")
    def action_cycle_mode(self) -> None:
        sess = self.active_session
        idx = (MODE_ORDER.index(sess.mode) + 1) % len(MODE_ORDER)
        sess.mode = MODE_ORDER[idx]
        self._render_status_strip()
        self._render_sidebar()
        self._render_composer_badges()
        self.notify(f"Mode: {MODE_LABELS[sess.mode]}", timeout=2)

    @on(Button.Pressed, "#btn-side-ctx")
    def action_edit_context(self) -> None:
        def _after(new_ctx: str | None) -> None:
            if new_ctx is None:
                return
            self.active_session.context = new_ctx or None
            self._render_sidebar()
            self._render_composer_badges()
            msg = "Grounding context attached." if new_ctx else "Grounding context cleared."
            self.notify(msg, timeout=2)
            self.query_one("#prompt-input", Input).focus()

        self.push_screen(ContextModal(self.active_session.context), _after)

    @on(Button.Pressed, "#btn-side-help")
    def action_show_help(self) -> None:
        self.push_screen(HelpModal())

    def action_toggle_sidebar(self) -> None:
        sb = self.query_one("#sidebar")
        sb.display = not sb.display

    def action_toggle_inspector(self) -> None:
        insp = self.query_one("#inspector")
        insp.display = not insp.display

    def action_close_session(self) -> None:
        if len(self.session_order) <= 1:
            sess = self.active_session
            sess.entries = sess.entries[:1]
            self._render_all()
            self.notify("Reset single remaining session.", timeout=2)
            return
        cur_idx = self.session_order.index(self.active_session_id)
        del self.sessions[self.active_session_id]
        self.session_order.pop(cur_idx)
        self.active_session_id = self.session_order[max(0, cur_idx - 1)]
        self._render_all()

    def action_next_session(self) -> None:
        if len(self.session_order) <= 1:
            return
        idx = (self.session_order.index(self.active_session_id) + 1) % len(self.session_order)
        self.active_session_id = self.session_order[idx]
        self._render_all()

    @on(Button.Pressed, "#btn-send")
    def _on_send_clicked(self) -> None:
        self._submit_prompt()

    @on(Input.Submitted, "#prompt-input")
    def _on_input_submitted(self) -> None:
        self._submit_prompt()

    def _submit_prompt(self) -> None:
        inp = self.query_one("#prompt-input", Input)
        raw = inp.value.strip()
        if not raw:
            return
        inp.value = ""

        if raw.startswith("/"):
            self._handle_slash_command(raw)
            return

        sess = self.active_session
        if sess.busy:
            self.notify("This session is still generating. Switch tabs or wait a moment.", severity="warning")
            return

        self._dispatch_turn(sess, raw, force_mode=None)

    def _handle_slash_command(self, cmd_line: str) -> None:
        parts = cmd_line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        sess = self.active_session

        if cmd == "/help":
            self.action_show_help()
            return

        if cmd == "/new":
            model_name = arg or sess.model
            new_sess = self._create_session_obj(model=model_name, mode=sess.mode)
            self.sessions[new_sess.session_id] = new_sess
            self.session_order.append(new_sess.session_id)
            self.active_session_id = new_sess.session_id
            self._render_all()
            return

        if cmd == "/model":
            if not arg:
                self.action_switch_model()
                return
            sess.model = arg
            sess.entries.append(ChatEntry(role="system", text=f"Switched model to `{arg}`."))
            self._render_all()
            return

        if cmd == "/models":
            if self.available_models:
                listing = "\n".join(f"- `{m}`" for m in self.available_models)
                text = f"Installed Ollama models:\n{listing}"
            else:
                text = "No models returned by Ollama. Make sure `ollama serve` is running."
            sess.entries.append(ChatEntry(role="system", text=text))
            self._render_chat()
            return

        if cmd == "/mode":
            if arg in MODE_ORDER:
                sess.mode = arg  # type: ignore[assignment]
                self._render_all()
            else:
                sess.entries.append(ChatEntry(role="system", text="Usage: `/mode hone|baseline|compare`"))
                self._render_chat()
            return

        if cmd == "/compare":
            if not arg:
                sess.entries.append(ChatEntry(role="system", text="Usage: `/compare <your prompt>`"))
                self._render_chat()
                return
            if sess.busy:
                self.notify("Session busy.", severity="warning")
                return
            self._dispatch_turn(sess, arg, force_mode="compare")
            return

        if cmd == "/context":
            if not arg:
                self.action_edit_context()
                return
            if arg.lower() == "clear":
                sess.context = None
                self._render_composer_badges()
                self._render_sidebar()
                self.notify("Context cleared.", timeout=2)
                return
            sess.context = arg
            self._render_composer_badges()
            self._render_sidebar()
            self.notify("Grounding context set.", timeout=2)
            return

        if cmd == "/rename":
            if arg:
                sess.title = arg
                self._render_status_strip()
                self._render_sidebar()
            return

        if cmd == "/clear":
            sess.entries = sess.entries[:1]
            self._render_all()
            return

        if cmd == "/export":
            out_dir = Path("exports")
            out_dir.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = out_dir / f"{sess.title.lower().replace(' ', '_')}_{stamp}.json"
            payload = {
                "title": sess.title,
                "model": sess.model,
                "mode": sess.mode,
                "context": sess.context,
                "entries": [
                    {
                        "role": e.role,
                        "text": e.text,
                        "timestamp": e.timestamp,
                        "confidence": e.result.confidence if e.result else None,
                        "task_type": e.result.task_type if e.result else None,
                        "checks": e.result.checks if e.result else None,
                    }
                    for e in sess.entries
                ],
            }
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            sess.entries.append(ChatEntry(role="system", text=f"Exported session to `{out_file.resolve()}`."))
            self._render_chat()
            return

        sess.entries.append(ChatEntry(role="system", text=f"Unknown command `{cmd}`. Type `/help` for options."))
        self._render_chat()

    def _dispatch_turn(
        self,
        sess: ChatSession,
        prompt: str,
        *,
        force_mode: SessionMode | None,
    ) -> None:
        if sess.turn_count == 0 and sess.title.startswith("Chat "):
            clean = prompt.replace("\n", " ").strip()
            sess.title = clean[:24] + ("…" if len(clean) > 24 else "")

        history = sess.history_for_llm()
        sess.entries.append(ChatEntry(role="user", text=prompt))
        sess.busy = True
        run_mode: SessionMode = force_mode or sess.mode

        self._render_all()
        self._run_inference_worker(
            session_id=sess.session_id,
            model=sess.model,
            prompt=prompt,
            mode=run_mode,
            context=sess.context,
            history=history,
        )

    @work(thread=True)
    def _run_inference_worker(
        self,
        *,
        session_id: str,
        model: str,
        prompt: str,
        mode: SessionMode,
        context: str | None,
        history: list[dict[str, str]],
    ) -> None:
        client = OllamaClient(model=model, base_url=self.base_url)
        engine = HoneEngine(client, HoneConfig())
        try:
            if mode == "baseline":
                b_prompt = f"Context:\n{context}\n\nQuestion:\n{prompt}" if context else prompt
                res = engine.baseline(b_prompt, history=history)
                self.call_from_thread(self._on_turn_complete, session_id, mode, res, None, None)
            elif mode == "compare":
                b_prompt = f"Context:\n{context}\n\nQuestion:\n{prompt}" if context else prompt
                b_res = engine.baseline(b_prompt, history=history)
                h_res = engine.generate(prompt, context=context, history=history)
                self.call_from_thread(self._on_turn_complete, session_id, mode, h_res, b_res, None)
            else:
                res = engine.generate(prompt, context=context, history=history)
                self.call_from_thread(self._on_turn_complete, session_id, mode, res, None, None)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._on_turn_complete, session_id, mode, None, None, str(exc))

    def _on_turn_complete(
        self,
        session_id: str,
        mode: SessionMode,
        result: HoneResult | None,
        baseline_result: HoneResult | None,
        error: str | None,
    ) -> None:
        sess = self.sessions.get(session_id)
        if sess is None:
            return
        sess.busy = False

        if error:
            sess.entries.append(ChatEntry(role="error", text=error))
        elif mode == "compare" and result is not None:
            sess.entries.append(
                ChatEntry(
                    role="compare",
                    text=result.answer,
                    result=result,
                    baseline_result=baseline_result,
                )
            )
        elif result is not None:
            sess.entries.append(ChatEntry(role="assistant", text=result.answer, result=result))

        if session_id == self.active_session_id:
            self._render_all()
        else:
            self._render_sidebar()
            self.notify(f"Reply ready in '{sess.title}'", timeout=3)


def launch_tui(
    models: list[str] | None = None,
    *,
    base_url: str = "http://127.0.0.1:11434",
    mode: SessionMode = "hone",
) -> int:
    """Launch the HoneLM multi-session Textual TUI."""
    app = HoneTUI(initial_models=models, base_url=base_url, initial_mode=mode)
    app.run()
    return 0
