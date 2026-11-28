"""Multi-session Terminal UI (TUI) for HoneLM built with Textual & Rich."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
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
    "hone": "HoneLM",
    "baseline": "Baseline",
    "compare": "Compare",
}

MODE_DESCRIPTIONS: dict[SessionMode, str] = {
    "hone": "Verification-first inference",
    "baseline": "Single-pass raw model",
    "compare": "Side-by-side raw vs HoneLM",
}

MODE_ORDER: list[SessionMode] = ["hone", "baseline", "compare"]

STARTER_PROMPTS: list[tuple[str, str, str]] = [
    (
        "starter-math",
        "Math check  —  15% rise then 10% drop on an $80 item",
        "A shirt costs $80. Its price rises 15% in May and drops 10% in June. What is the final price?",
    ),
    (
        "starter-trap",
        "Hallucination trap  —  nonexistent Python quantum_socket module",
        "What is the default network port used by Python's standard library quantum_socket module?",
    ),
    (
        "starter-json",
        "Structured JSON  —  strict alert object with severity & retryable",
        "Return a valid JSON object for alert 'Database timeout' with severity 'high' and retryable true.",
    ),
]


@dataclass
class ChatEntry:
    """Single rendered turn inside a chat session."""

    role: Literal["user", "assistant", "compare", "system", "error"]
    text: str
    result: HoneResult | None = None
    baseline_result: HoneResult | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M"))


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
    """Modal dialog to open a new chat session or update model and mode."""

    CSS = """
    NewSessionModal {
        align: center middle;
        background: rgba(8, 11, 16, 0.78);
    }
    #modal-box {
        width: 62;
        height: auto;
        background: #161b22;
        border: solid #3fb998;
        padding: 1 2;
    }
    #modal-title {
        text-style: bold;
        color: #e6edf3;
        margin-bottom: 1;
    }
    .field-label {
        margin-top: 1;
        color: #8b949e;
    }
    #modal-box Select, #modal-box Input {
        background: #0d1117;
        border: solid #2b3544;
        color: #e6edf3;
    }
    #modal-box Select:focus, #modal-box Input:focus {
        border: solid #3fb998;
    }
    #modal-actions {
        margin-top: 2;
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
            ("HoneLM — verification-first inference", "hone"),
            ("Baseline — single-pass raw model", "baseline"),
            ("Compare — side-by-side raw vs HoneLM", "compare"),
        ]
        with Vertical(id="modal-box"):
            yield Label(self.heading, id="modal-title")
            yield Label("Installed model", classes="field-label")
            yield Select(opts, value=self.default_model, id="model-select")
            yield Label("Or enter another model tag", classes="field-label")
            yield Input(placeholder="e.g. qwen2.5:0.5b, gemma3:1b, llama3.2:1b", id="custom-model")
            yield Label("Verification mode", classes="field-label")
            yield Select(mode_opts, value=self.default_mode, id="mode-select")
            with Horizontal(id="modal-actions"):
                yield Button("Cancel", id="btn-cancel", classes="ghost-btn")
                yield Button("Open chat", id="btn-confirm", classes="primary-btn")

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
    """Modal dialog to attach, edit, or clear grounding context."""

    CSS = """
    ContextModal {
        align: center middle;
        background: rgba(8, 11, 16, 0.78);
    }
    #ctx-box {
        width: 78;
        height: 24;
        background: #161b22;
        border: solid #3fb998;
        padding: 1 2;
    }
    #ctx-title {
        text-style: bold;
        color: #e6edf3;
        margin-bottom: 1;
    }
    #ctx-hint {
        color: #8b949e;
        margin-bottom: 1;
    }
    #ctx-area {
        height: 1fr;
        background: #0d1117;
        border: solid #2b3544;
        color: #e6edf3;
    }
    #ctx-area:focus {
        border: solid #3fb998;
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
            yield Label("Grounding context", id="ctx-title")
            yield Label(
                "Paste reference text for this chat. HoneLM will verify answers against it and abstain on missing facts.",
                id="ctx-hint",
            )
            yield TextArea(self.current_context, id="ctx-area")
            with Horizontal(id="ctx-actions"):
                yield Button("Clear", id="ctx-clear", classes="warn-btn")
                yield Button("Cancel", id="ctx-cancel", classes="ghost-btn")
                yield Button("Save context", id="ctx-save", classes="primary-btn")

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
    """Clean reference modal for keyboard shortcuts and slash commands."""

    CSS = """
    HelpModal {
        align: center middle;
        background: rgba(8, 11, 16, 0.78);
    }
    #help-box {
        width: 72;
        height: auto;
        max-height: 28;
        background: #161b22;
        border: solid #2b3544;
        padding: 1 2;
    }
    #help-close {
        margin-top: 1;
    }
    """

    BINDINGS = [Binding("escape", "close", "Close"), Binding("enter", "close", "Close")]

    def compose(self) -> ComposeResult:
        md = """
## HoneLM shortcuts & commands

**Keyboard**
- `Ctrl+N` — Open a new concurrent chat session
- `Ctrl+O` — Switch model or mode for this chat
- `Ctrl+M` — Cycle mode (`HoneLM` / `Baseline` / `Compare`)
- `Ctrl+G` — Attach or edit grounding context
- `Ctrl+B` — Show or hide the chat rail
- `Ctrl+I` — Show or hide the verification panel
- `Ctrl+Tab` — Switch to the next open chat
- `Ctrl+W` — Close the active chat

**Slash commands**
- `/new [model]` — Open another chat session
- `/model <name>` — Change this chat's model
- `/models` — Show locally installed Ollama models
- `/mode hone|baseline|compare` — Set verification mode
- `/compare <prompt>` — Run Baseline and HoneLM side-by-side once
- `/context <text>` or `/context clear` — Attach or remove grounding text
- `/rename <title>` — Rename the active chat
- `/export` — Save this transcript to `exports/`
- `/clear` — Clear messages in this chat
"""
        with Vertical(id="help-box"):
            yield Markdown(md)
            yield Button("Close", id="help-close", classes="primary-btn")

    def action_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#help-close")
    def _close(self) -> None:
        self.dismiss(None)


class StarterButton(Button):
    """Clickable prompt starter shown in an empty chat session."""

    def __init__(self, label: str, prompt_text: str) -> None:
        super().__init__(label, classes="starter-btn")
        self.prompt_text = prompt_text


# ---------------------------------------------------------------------------
# Sidebar Session Item Widget
# ---------------------------------------------------------------------------
class SessionListItem(ListItem):
    """Compact two-line session row in the left chat rail."""

    def __init__(self, session: ChatSession, is_active: bool) -> None:
        super().__init__()
        self.session_id = session.session_id
        self.session = session
        self.is_active = is_active
        if is_active:
            self.add_class("active-session")

    def compose(self) -> ComposeResult:
        if self.session.busy:
            dot = "[#e3b341]●[/]"
        elif self.is_active:
            dot = "[#3fb998]◆[/]"
        else:
            dot = "[#485466]○[/]"

        title = self.session.title.strip()
        if len(title) > 22:
            title = title[:21] + "…"

        model_short = self.session.model
        if len(model_short) > 15:
            model_short = model_short[:14] + "…"

        mode_label = MODE_LABELS[self.session.mode]
        mode_color = {
            "hone": "#3fb998",
            "baseline": "#e3b341",
            "compare": "#58a6ff",
        }[self.session.mode]
        ctx_pin = " [dim]doc[/]" if self.session.context else ""

        yield Static(
            f"{dot} [bold #e6edf3]{title}[/]{ctx_pin}\n"
            f"  [#8b949e]{model_short}[/]  [{mode_color}]{mode_label}[/]",
            classes="session-row-text",
        )


# ---------------------------------------------------------------------------
# Main HoneLM Multi-Session TUI Application
# ---------------------------------------------------------------------------
class HoneTUI(App[None]):
    """Distinctive obsidian-and-honed-teal multi-session TUI for small LLMs."""

    TITLE = "HoneLM"

    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }

    /* Shared flat button styling */
    Button {
        background: #1c232e;
        color: #e6edf3;
        border: solid #2b3544;
        height: 3;
        padding: 0 2;
    }
    Button:hover {
        background: #252e3d;
        border: solid #3d4b60;
    }
    Button:focus {
        border: solid #3fb998;
    }
    Button.primary-btn {
        background: #173a34;
        color: #7ee7c8;
        border: solid #3fb998;
    }
    Button.primary-btn:hover {
        background: #1f4c44;
    }
    Button.ghost-btn {
        background: transparent;
        color: #8b949e;
        border: solid #2b3544;
    }
    Button.warn-btn {
        background: #332712;
        color: #e3b341;
        border: solid #9e7622;
    }

    /* Top instrument bar */
    #topbar {
        height: 3;
        background: #161b22;
        border-bottom: solid #2b3544;
        padding: 0 2;
        align: left middle;
    }
    #brand {
        color: #3fb998;
        text-style: bold;
        width: auto;
        margin-right: 2;
    }
    #topbar-session {
        width: 1fr;
        color: #e6edf3;
    }
    #topbar-ollama {
        width: auto;
        color: #8b949e;
    }

    #workspace {
        height: 1fr;
    }

    /* Left chat rail */
    #sidebar {
        width: 32;
        background: #161b22;
        border-right: solid #2b3544;
        padding: 1 1 0 1;
    }
    #sidebar-header {
        height: 3;
        align: left middle;
        margin-bottom: 1;
    }
    #sidebar-title {
        width: 1fr;
        color: #8b949e;
        text-style: bold;
        padding-left: 1;
    }
    #btn-new-session {
        width: auto;
        min-width: 10;
        height: 3;
        padding: 0 1;
    }
    #session-list {
        height: 1fr;
        background: transparent;
        border: none;
    }
    #session-list > ListItem {
        background: transparent;
        padding: 0 1;
        margin-bottom: 1;
        height: auto;
    }
    #session-list > ListItem.active-session {
        background: #1c232e;
        border-left: thick #3fb998;
    }
    #session-list > ListItem.--highlight {
        background: #212a38;
    }
    #sidebar-actions {
        height: auto;
        padding: 1 0;
        border-top: solid #2b3544;
    }
    #sidebar-actions Button {
        width: 100%;
        height: 3;
        margin-bottom: 1;
        background: #12171e;
        color: #c9d1d9;
        border: solid #242d3b;
    }
    #sidebar-actions Button:hover {
        background: #1c232e;
        border: solid #3fb998;
        color: #e6edf3;
    }

    /* Center conversational stage */
    #chat-pane {
        width: 1fr;
        height: 1fr;
        background: #0d1117;
    }
    #chat-scroll {
        height: 1fr;
        padding: 1 3;
    }

    /* Empty state bench */
    .welcome-panel {
        max-width: 84;
        margin: 1 0 2 0;
        padding: 1 2;
        background: #161b22;
        border-left: thick #3fb998;
    }
    .welcome-title {
        text-style: bold;
        color: #e6edf3;
        margin-bottom: 1;
    }
    .welcome-sub {
        color: #8b949e;
        margin-bottom: 1;
    }
    .starter-btn {
        width: 100%;
        height: 3;
        margin-top: 1;
        padding: 0 2;
        background: #12171e;
        color: #c9d1d9;
        border: solid #2b3544;
        content-align: left middle;
    }
    .starter-btn:hover {
        background: #1c232e;
        border: solid #3fb998;
        color: #e6edf3;
    }

    /* Message turns */
    .msg-card {
        max-width: 88;
        margin-bottom: 1;
        padding: 1 2;
    }
    .msg-user {
        background: #131b26;
        border-left: thick #58a6ff;
    }
    .msg-assistant {
        background: #161b22;
        border-left: thick #3fb998;
    }
    .msg-abstained {
        background: #191815;
        border-left: thick #e3b341;
    }
    .msg-baseline {
        background: #161b22;
        border-left: thick #8b949e;
    }
    .msg-system {
        background: #12171e;
        border-left: thick #2b3544;
        color: #8b949e;
    }
    .msg-error {
        background: #231518;
        border-left: thick #f47067;
    }
    .msg-header {
        color: #8b949e;
        margin-bottom: 1;
    }
    .msg-footer {
        margin-top: 1;
        padding-top: 1;
        border-top: solid #242d3b;
        color: #8b949e;
    }

    /* Side-by-side compare */
    .compare-grid {
        max-width: 96;
        height: auto;
        margin-bottom: 1;
    }
    .compare-col {
        width: 1fr;
        background: #161b22;
        padding: 1 2;
        margin-right: 1;
    }
    .compare-base {
        border-left: thick #f47067;
    }
    .compare-hone {
        border-left: thick #3fb998;
        margin-right: 0;
    }

    /* Context banner + composer dock */
    #context-banner {
        height: auto;
        background: #152423;
        color: #7ee7c8;
        border-top: solid #2b3544;
        padding: 0 3;
        display: none;
    }
    #context-banner.visible {
        display: block;
    }
    #composer {
        height: 5;
        padding: 1 3;
        background: #161b22;
        border-top: solid #2b3544;
        align: left middle;
    }
    #prompt-input {
        width: 1fr;
        height: 3;
        background: #0d1117;
        color: #e6edf3;
        border: solid #2b3544;
        margin-right: 1;
    }
    #prompt-input:focus {
        border: solid #3fb998;
    }
    #btn-mode {
        width: auto;
        min-width: 12;
        height: 3;
        margin-right: 1;
    }
    #btn-send {
        width: auto;
        min-width: 9;
        height: 3;
    }

    /* Right verification bench */
    #inspector {
        width: 36;
        background: #161b22;
        border-left: solid #2b3544;
        padding: 1 2;
    }
    #inspector-title {
        text-style: bold;
        color: #e6edf3;
        margin-bottom: 1;
        padding-bottom: 1;
        border-bottom: solid #2b3544;
    }
    #inspector-hero {
        background: #12171e;
        border: solid #242d3b;
        padding: 1 2;
        margin-bottom: 1;
    }
    #inspector-body {
        color: #c9d1d9;
    }

    Footer {
        background: #161b22;
        color: #8b949e;
    }
    """

    BINDINGS = [
        Binding("ctrl+n", "new_session", "New chat", show=True),
        Binding("ctrl+o", "switch_model", "Model", show=True),
        Binding("ctrl+m", "cycle_mode", "Mode", show=True),
        Binding("ctrl+g", "edit_context", "Context", show=True),
        Binding("ctrl+b", "toggle_sidebar", "Chats", show=True),
        Binding("ctrl+i", "toggle_inspector", "Inspect", show=True),
        Binding("ctrl+w", "close_session", "Close", show=False),
        Binding("ctrl+tab", "next_session", "Next chat", show=False),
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
        return ChatSession(session_id=sid, title=sess_title, model=model, mode=mode)

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Label("HoneLM", id="brand")
            yield Static("", id="topbar-session")
            yield Static("", id="topbar-ollama")
        with Horizontal(id="workspace"):
            with Vertical(id="sidebar"):
                with Horizontal(id="sidebar-header"):
                    yield Label("Chats", id="sidebar-title")
                    yield Button("+ New", id="btn-new-session", classes="primary-btn")
                yield ListView(id="session-list")
                with Vertical(id="sidebar-actions"):
                    yield Button("Switch model", id="btn-side-model")
                    yield Button("Add context", id="btn-side-ctx")
                    yield Button("Shortcuts (F1)", id="btn-side-help")
            with Vertical(id="chat-pane"):
                yield VerticalScroll(id="chat-scroll")
                yield Static("", id="context-banner")
                with Horizontal(id="composer"):
                    yield Input(
                        placeholder="Ask a question, or type /help for commands...",
                        id="prompt-input",
                    )
                    yield Button("HoneLM", id="btn-mode")
                    yield Button("Ask", id="btn-send", classes="primary-btn")
            with VerticalScroll(id="inspector"):
                yield Label("Verification", id="inspector-title")
                yield Static("", id="inspector-hero")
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
                f"Ollama unreachable at {self.base_url}. Start it with `ollama serve`.",
                severity="warning",
                timeout=6,
            )
        self._render_topbar()

    @property
    def active_session(self) -> ChatSession:
        return self.sessions[self.active_session_id]

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render_all(self) -> None:
        self._render_topbar()
        self._render_sidebar()
        self._render_chat()
        self._render_inspector()
        self._render_composer_badges()

    def _render_topbar(self) -> None:
        sess = self.active_session
        mode_color = {"hone": "#3fb998", "baseline": "#e3b341", "compare": "#58a6ff"}[sess.mode]
        busy_tag = "   [#e3b341]verifying…[/]" if sess.busy else ""
        self.query_one("#topbar-session", Static).update(
            f"[bold #e6edf3]{sess.title}[/]   [#8b949e]{sess.model}[/]   "
            f"[{mode_color}]{MODE_LABELS[sess.mode]}[/]{busy_tag}"
        )
        if self.available_models:
            ol = f"[#3fb998]●[/] [#8b949e]{len(self.available_models)} local models[/]"
        else:
            ol = "[#e3b341]○[/] [#8b949e]Ollama offline[/]"
        self.query_one("#topbar-ollama", Static).update(ol)

    def _render_composer_badges(self) -> None:
        sess = self.active_session
        btn = self.query_one("#btn-mode", Button)
        btn.label = MODE_LABELS[sess.mode]
        btn.remove_class("primary-btn", "warn-btn")
        if sess.mode == "hone":
            btn.add_class("primary-btn")
        elif sess.mode == "baseline":
            btn.add_class("warn-btn")

        banner = self.query_one("#context-banner", Static)
        if sess.context:
            preview = sess.context.replace("\n", " ")[:76]
            banner.update(f"Grounding context attached ({len(sess.context)} chars): \"{preview}…\"  (Ctrl+G to edit)")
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

        if not sess.entries and not sess.busy:
            welcome = Vertical(classes="welcome-panel")
            scroll.mount(welcome)
            welcome.mount(
                Static(
                    f"[bold #e6edf3]{sess.title}[/] on [#3fb998]{sess.model}[/] ({MODE_DESCRIPTIONS[sess.mode]})",
                    classes="welcome-title",
                )
            )
            welcome.mount(
                Static(
                    "Ask anything below, switch modes with Ctrl+M to compare raw vs verified output, "
                    "or start with one of these checks:",
                    classes="welcome-sub",
                )
            )
            for _bid, label, prompt_txt in STARTER_PROMPTS:
                welcome.mount(StarterButton(label, prompt_txt))
            return

        for entry in sess.entries:
            if entry.role == "user":
                card = Vertical(classes="msg-card msg-user")
                scroll.mount(card)
                card.mount(Static(f"[bold #58a6ff]You[/]   [#8b949e]{entry.timestamp}[/]", classes="msg-header"))
                card.mount(Markdown(entry.text))

            elif entry.role == "assistant":
                res = entry.result
                abstained = bool(res and res.abstained)
                is_base = bool(res and res.task_type == "baseline")
                cls = (
                    "msg-card msg-abstained"
                    if abstained
                    else ("msg-card msg-baseline" if is_base else "msg-card msg-assistant")
                )
                card = Vertical(classes=cls)
                scroll.mount(card)
                if res:
                    speaker = "[bold #8b949e]Baseline[/]" if is_base else "[bold #3fb998]HoneLM[/]"
                    badge = self._format_result_badge(res)
                    card.mount(
                        Static(f"{speaker}  [#8b949e]{sess.model}[/]   {badge}   [#8b949e]{entry.timestamp}[/]", classes="msg-header")
                    )
                else:
                    card.mount(Static(f"[bold #3fb998]HoneLM[/]  [#8b949e]{sess.model}[/]", classes="msg-header"))
                card.mount(Markdown(entry.text))
                if res:
                    checks_txt = ", ".join(res.checks)
                    card.mount(
                        Static(
                            f"Route: [#58a6ff]{res.task_type}[/]   "
                            f"Calls: {res.llm_calls}   "
                            f"Tokens: {res.total_tokens}   "
                            f"{res.latency_ms / 1000.0:.2f}s\n"
                            f"[#6e7681]{checks_txt}[/]",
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

                b_meta = (
                    f"{b_res.total_tokens} tok, {b_res.latency_ms / 1000.0:.2f}s"
                    if b_res
                    else ""
                )
                left.mount(Static(f"[bold #f47067]Raw model[/]   [#8b949e]{b_meta}[/]", classes="msg-header"))
                left.mount(Markdown(b_res.answer if b_res else "(no response)"))

                h_badge = self._format_result_badge(h_res) if h_res else ""
                h_meta = (
                    f"{h_res.total_tokens} tok, {h_res.latency_ms / 1000.0:.2f}s"
                    if h_res
                    else ""
                )
                right.mount(
                    Static(f"[bold #3fb998]HoneLM[/]   {h_badge}   [#8b949e]{h_meta}[/]", classes="msg-header")
                )
                right.mount(Markdown(h_res.answer if h_res else "(no response)"))

            elif entry.role == "system":
                card = Vertical(classes="msg-card msg-system")
                scroll.mount(card)
                card.mount(Markdown(entry.text))

            elif entry.role == "error":
                card = Vertical(classes="msg-card msg-error")
                scroll.mount(card)
                card.mount(Static(f"[bold #f47067]Request failed[/]   [#8b949e]{entry.timestamp}[/]", classes="msg-header"))
                card.mount(Static(entry.text))

        if sess.busy:
            loading = Vertical(classes="msg-card msg-system")
            scroll.mount(loading)
            loading.mount(Static(f"[#e3b341]Running {MODE_LABELS[sess.mode]} verification on {sess.model}…[/]"))

        scroll.scroll_end(animate=False)

    def _render_inspector(self) -> None:
        sess = self.active_session
        hero = self.query_one("#inspector-hero", Static)
        body = self.query_one("#inspector-body", Static)

        verified_results = [e.result for e in sess.entries if e.result is not None]
        if not verified_results:
            hero.update("[bold #e6edf3]Ready[/]\n[#8b949e]Send a prompt to inspect confidence, route, and checks.[/]")
            body.update(
                f"[#8b949e]Active model[/]  {sess.model}\n"
                f"[#8b949e]Mode[/]          {MODE_LABELS[sess.mode]}\n"
                f"[#8b949e]Context[/]       {'Attached' if sess.context else 'None'}\n\n"
                "[#6e7681]Tip: Compare mode runs raw 1-pass alongside HoneLM so you can spot prevented errors.[/]"
            )
            return

        last = verified_results[-1]
        pct = int(round(last.confidence * 100))
        filled = max(0, min(18, round(last.confidence * 18)))
        if last.abstained:
            accent = "#e3b341"
            status_note = "Abstained safely instead of guessing"
        elif last.task_type == "baseline":
            accent = "#8b949e"
            status_note = "Unverified raw single-pass output"
        elif pct >= 75:
            accent = "#3fb998"
            status_note = "Verified across consistency checks"
        else:
            accent = "#e3b341"
            status_note = "Lower agreement across sampled paths"

        bar = f"[{accent}]{'━' * filled}[/][#2b3544]{'─' * (18 - filled)}[/]"
        hero.update(
            f"[bold {accent}]{pct}%[/]  [#8b949e]HoneScore[/]\n"
            f"{bar}\n"
            f"[#c9d1d9]{status_note}[/]"
        )

        avg_conf = sum(r.confidence for r in verified_results) / len(verified_results)
        abstained_cnt = sum(1 for r in verified_results if r.abstained)
        total_tok = sum(r.total_tokens for r in verified_results)
        checks_lines = "\n".join(f"[#3fb998]•[/] {c}" for c in last.checks)

        body.update(
            f"[bold #e6edf3]Latest turn[/]\n"
            f"[#8b949e]Route[/]      [#58a6ff]{last.task_type}[/]\n"
            f"[#8b949e]Paths[/]      {last.paths_sampled} sampled ({last.llm_calls} calls)\n"
            f"[#8b949e]Compute[/]    {last.total_tokens} tok in {last.latency_ms / 1000.0:.2f}s\n\n"
            f"[bold #e6edf3]Checks run[/]\n{checks_lines}\n\n"
            f"[bold #e6edf3]Session totals[/]\n"
            f"[#8b949e]Turns[/]      {sess.turn_count}\n"
            f"[#8b949e]Avg score[/]  {avg_conf * 100:.0f}%\n"
            f"[#8b949e]Abstained[/]  {abstained_cnt}\n"
            f"[#8b949e]Tokens[/]     {total_tok}"
        )

    @staticmethod
    def _format_result_badge(res: HoneResult) -> str:
        pct = int(round(res.confidence * 100))
        if res.abstained:
            return f"[#e3b341]Abstained ({pct}%)[/]"
        if res.task_type == "baseline":
            return "[#8b949e]Raw 1-pass[/]"
        color = "#3fb998" if pct >= 75 else "#e3b341"
        return f"[{color}]{pct}% verified[/]"

    # ------------------------------------------------------------------
    # Actions & Events
    # ------------------------------------------------------------------
    @on(Button.Pressed, ".starter-btn")
    def _on_starter_clicked(self, event: Button.Pressed) -> None:
        btn = event.button
        if isinstance(btn, StarterButton) and not self.active_session.busy:
            self._dispatch_turn(self.active_session, btn.prompt_text, force_mode=None)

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
                heading="New chat session",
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
                ChatEntry(role="system", text=f"Updated chat to `{model_name}` in **{MODE_LABELS[mode]}** mode.")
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
        self._render_topbar()
        self._render_sidebar()
        self._render_composer_badges()
        self.notify(f"{MODE_LABELS[sess.mode]} — {MODE_DESCRIPTIONS[sess.mode]}", timeout=2)

    @on(Button.Pressed, "#btn-side-ctx")
    def action_edit_context(self) -> None:
        def _after(new_ctx: str | None) -> None:
            if new_ctx is None:
                return
            self.active_session.context = new_ctx or None
            self._render_sidebar()
            self._render_composer_badges()
            self._render_inspector()
            msg = "Context saved." if new_ctx else "Context cleared."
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
            sess.entries.clear()
            self._render_all()
            self.notify("Cleared chat.", timeout=2)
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
            self.notify("Still verifying this chat. Switch chats or wait for completion.", severity="warning")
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
                text = f"Local Ollama models:\n{listing}"
            else:
                text = "No models returned by Ollama. Start the server with `ollama serve`."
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
                self.notify("This chat is busy.", severity="warning")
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
                self._render_inspector()
                self.notify("Context cleared.", timeout=2)
                return
            sess.context = arg
            self._render_composer_badges()
            self._render_sidebar()
            self._render_inspector()
            self.notify("Context saved.", timeout=2)
            return

        if cmd == "/rename":
            if arg:
                sess.title = arg
                self._render_topbar()
                self._render_sidebar()
            return

        if cmd == "/clear":
            sess.entries.clear()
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
            sess.entries.append(ChatEntry(role="system", text=f"Saved transcript to `{out_file.resolve()}`."))
            self._render_chat()
            return

        sess.entries.append(ChatEntry(role="system", text=f"Unknown command `{cmd}`. Press `F1` or type `/help`."))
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
            sess.title = clean[:22] + ("…" if len(clean) > 22 else "")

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
