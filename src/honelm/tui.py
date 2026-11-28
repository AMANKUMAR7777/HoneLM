"""Multi-session Terminal UI (TUI) for HoneLM built with Textual & Rich."""

from __future__ import annotations

import atexit
import json
import signal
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
    OptionList,
    Static,
    TextArea,
)
from textual.widgets.option_list import Option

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
    """Quick-filter modal to select a model (switch active chat or open new chat)."""

    CSS = """
    NewSessionModal {
        align: center middle;
        background: rgba(12, 14, 18, 0.78);
    }
    #modal-box {
        width: 58;
        height: auto;
        max-height: 28;
        background: #171a21;
        border: solid #303643;
        padding: 1 2;
    }
    #modal-title {
        text-style: bold;
        color: #d8dee9;
        margin-bottom: 1;
    }
    #model-filter {
        background: #111318;
        border: solid #2a303c;
        color: #d8dee9;
        margin-bottom: 1;
    }
    #model-filter:focus {
        border: solid #6f8ba6;
    }
    #model-options {
        height: auto;
        max-height: 12;
        background: #111318;
        border: solid #262b36;
        color: #d8dee9;
        margin-bottom: 1;
    }
    #model-options:focus {
        border: solid #6f8ba6;
    }
    #mode-row {
        height: 3;
        align: left middle;
        margin-bottom: 1;
    }
    .mode-chip {
        height: 3;
        margin-right: 1;
        background: #1c2029;
        color: #9aa4b6;
        border: solid #2a303c;
    }
    .mode-chip.selected-chip {
        background: #222936;
        color: #d8dee9;
        border: solid #6f8ba6;
    }
    #modal-hint {
        color: #7b8496;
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
        self.all_models = list(dict.fromkeys([*models, default_model]))
        self.default_model = default_model
        self.selected_mode: SessionMode = default_mode

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Label(self.heading, id="modal-title")
            yield Input(placeholder="Filter installed models or type any tag…", id="model-filter")
            yield OptionList(*[Option(m, id=m) for m in self.all_models], id="model-options")
            with Horizontal(id="mode-row"):
                for m in MODE_ORDER:
                    cls = "mode-chip selected-chip" if m == self.selected_mode else "mode-chip"
                    yield Button(MODE_LABELS[m], id=f"chip-{m}", classes=cls)
            yield Static("Enter to select highlighted model, or type a tag above.", id="modal-hint")
            with Horizontal(id="modal-actions"):
                yield Button("Cancel", id="btn-cancel", classes="ghost-btn")
                yield Button("Use model", id="btn-confirm", classes="primary-btn")

    def on_mount(self) -> None:
        opt_list = self.query_one("#model-options", OptionList)
        if self.default_model in self.all_models:
            opt_list.highlighted = self.all_models.index(self.default_model)
        self.query_one("#model-filter", Input).focus()

    @on(Input.Changed, "#model-filter")
    def _filter_models(self, event: Input.Changed) -> None:
        q = event.value.strip().lower()
        opt_list = self.query_one("#model-options", OptionList)
        opt_list.clear_options()
        matches = [m for m in self.all_models if q in m.lower()] if q else self.all_models
        for m in matches:
            opt_list.add_option(Option(m, id=m))
        if matches:
            opt_list.highlighted = 0

    @on(Input.Submitted, "#model-filter")
    def _submit_filter(self) -> None:
        self._confirm_choice()

    @on(OptionList.OptionSelected, "#model-options")
    def _option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            self.dismiss((str(event.option.id), self.selected_mode))

    @on(Button.Pressed, ".mode-chip")
    def _pick_mode(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("chip-"):
            mode = bid.removeprefix("chip-")
            if mode in MODE_ORDER:
                self.selected_mode = mode  # type: ignore[assignment]
                for m in MODE_ORDER:
                    b = self.query_one(f"#chip-{m}", Button)
                    if m == mode:
                        b.add_class("selected-chip")
                    else:
                        b.remove_class("selected-chip")

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-confirm")
    def _on_confirm(self) -> None:
        self._confirm_choice()

    def _confirm_choice(self) -> None:
        typed = self.query_one("#model-filter", Input).value.strip()
        opt_list = self.query_one("#model-options", OptionList)
        if opt_list.option_count > 0 and opt_list.highlighted is not None:
            highlighted_opt = opt_list.get_option_at_index(opt_list.highlighted)
            chosen = str(highlighted_opt.id) if highlighted_opt.id else self.default_model
            # Prefer exact match or highlighted list item unless user typed a brand new tag
            if typed and typed not in self.all_models and opt_list.option_count == 0:
                chosen = typed
            elif typed and typed not in self.all_models and not any(typed.lower() in m.lower() for m in self.all_models):
                chosen = typed
        else:
            chosen = typed or self.default_model
        self.dismiss((chosen, self.selected_mode))


class ContextModal(ModalScreen[str | None]):
    """Modal dialog to attach, edit, or clear grounding context."""

    CSS = """
    ContextModal {
        align: center middle;
        background: rgba(12, 14, 18, 0.78);
    }
    #ctx-box {
        width: 76;
        height: 24;
        background: #171a21;
        border: solid #303643;
        padding: 1 2;
    }
    #ctx-title {
        text-style: bold;
        color: #d8dee9;
        margin-bottom: 1;
    }
    #ctx-hint {
        color: #7b8496;
        margin-bottom: 1;
    }
    #ctx-area {
        height: 1fr;
        background: #111318;
        border: solid #262b36;
        color: #d8dee9;
    }
    #ctx-area:focus {
        border: solid #6f8ba6;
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
                "Paste reference text for this chat. HoneLM checks answers against it and abstains on missing facts.",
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
        background: rgba(12, 14, 18, 0.78);
    }
    #help-box {
        width: 70;
        height: auto;
        max-height: 28;
        background: #171a21;
        border: solid #303643;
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
- `Ctrl+O` — Select or switch model for this chat
- `Ctrl+N` — Open a new concurrent chat session
- `Ctrl+M` — Cycle mode (`HoneLM` / `Baseline` / `Compare`)
- `Ctrl+G` — Attach or edit grounding context
- `Ctrl+B` — Show or hide the chat rail
- `Ctrl+I` — Show or hide the verification panel
- `Ctrl+Tab` — Switch to the next open chat
- `Ctrl+W` — Close the active chat

**Slash commands**
- `/new [model]` — Open another chat session
- `/model [name]` — Open model picker or switch directly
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
            dot = "[#c2a36b]●[/]"
        elif self.is_active:
            dot = "[#74a892]◆[/]"
        else:
            dot = "[#464e5e]○[/]"

        title = self.session.title.strip()
        if len(title) > 22:
            title = title[:21] + "…"

        model_short = self.session.model
        if len(model_short) > 15:
            model_short = model_short[:14] + "…"

        mode_label = MODE_LABELS[self.session.mode]
        mode_color = {
            "hone": "#74a892",
            "baseline": "#c2a36b",
            "compare": "#7c9bb8",
        }[self.session.mode]
        ctx_pin = " [dim]doc[/]" if self.session.context else ""

        yield Static(
            f"{dot} [bold #d8dee9]{title}[/]{ctx_pin}\n"
            f"  [#7b8496]{model_short}[/]  [{mode_color}]{mode_label}[/]",
            classes="session-row-text",
        )


# ---------------------------------------------------------------------------
# Main HoneLM Multi-Session TUI Application
# ---------------------------------------------------------------------------
class HoneTUI(App[None]):
    """Calm, low-glare matte charcoal & sage multi-session TUI for small LLMs."""

    TITLE = "HoneLM"

    CSS = """
    Screen {
        background: #111318;
        color: #d8dee9;
    }

    /* Shared calm flat button styling */
    Button {
        background: #1c2029;
        color: #d8dee9;
        border: solid #2a303c;
        height: 3;
        padding: 0 2;
    }
    Button:hover {
        background: #242936;
        border: solid #3b4354;
    }
    Button:focus {
        border: solid #6f8ba6;
    }
    Button.primary-btn {
        background: #222936;
        color: #d8dee9;
        border: solid #49576e;
    }
    Button.primary-btn:hover {
        background: #2a3342;
        border: solid #6f8ba6;
    }
    Button.ghost-btn {
        background: transparent;
        color: #7b8496;
        border: solid #262b36;
    }
    Button.warn-btn {
        background: #26221b;
        color: #c2a36b;
        border: solid #524531;
    }

    /* Top instrument bar */
    #topbar {
        height: 3;
        background: #161920;
        border-bottom: solid #262b36;
        padding: 0 2;
        align: left middle;
    }
    #brand {
        color: #d8dee9;
        text-style: bold;
        width: auto;
        margin-right: 2;
    }
    #topbar-session {
        width: 1fr;
        color: #9aa4b6;
    }
    #btn-model-pick {
        width: auto;
        min-width: 16;
        height: 3;
        margin-right: 2;
        background: #1c2029;
        color: #d8dee9;
        border: solid #2e3543;
        padding: 0 2;
    }
    #btn-model-pick:hover {
        border: solid #6f8ba6;
        background: #232834;
    }
    #topbar-ollama {
        width: auto;
        color: #7b8496;
    }

    #workspace {
        height: 1fr;
    }

    /* Left chat rail */
    #sidebar {
        width: 32;
        background: #161920;
        border-right: solid #262b36;
        padding: 1 1 0 1;
    }
    #sidebar-header {
        height: 3;
        align: left middle;
        margin-bottom: 1;
    }
    #sidebar-title {
        width: 1fr;
        color: #7b8496;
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
        background: #1c2029;
        border-left: solid #74a892;
    }
    #session-list > ListItem.--highlight {
        background: #212631;
    }
    #sidebar-actions {
        height: auto;
        padding: 1 0;
        border-top: solid #262b36;
    }
    #sidebar-actions Button {
        width: 100%;
        height: 3;
        margin-bottom: 1;
        background: #13161c;
        color: #9aa4b6;
        border: solid #242934;
    }
    #sidebar-actions Button:hover {
        background: #1c2029;
        border: solid #49576e;
        color: #d8dee9;
    }

    /* Center conversational stage */
    #chat-pane {
        width: 1fr;
        height: 1fr;
        background: #111318;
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
        background: #161920;
        border: solid #262b36;
    }
    .welcome-title {
        text-style: bold;
        color: #d8dee9;
        margin-bottom: 1;
    }
    .welcome-sub {
        color: #7b8496;
        margin-bottom: 1;
    }
    .starter-btn {
        width: 100%;
        height: 3;
        margin-top: 1;
        padding: 0 2;
        background: #13161c;
        color: #b7c0d0;
        border: solid #262b36;
        content-align: left middle;
    }
    .starter-btn:hover {
        background: #1c2029;
        border: solid #49576e;
        color: #d8dee9;
    }

    /* Message turns — restrained 1-cell matte accents */
    .msg-card {
        max-width: 88;
        margin-bottom: 1;
        padding: 1 2;
    }
    .msg-user {
        background: #151922;
        border-left: solid #6f8ba6;
    }
    .msg-assistant {
        background: #161920;
        border-left: solid #74a892;
    }
    .msg-abstained {
        background: #181715;
        border-left: solid #c2a36b;
    }
    .msg-baseline {
        background: #161920;
        border-left: solid #5c6578;
    }
    .msg-system {
        background: #13161c;
        border-left: solid #2a303c;
        color: #7b8496;
    }
    .msg-error {
        background: #1d1618;
        border-left: solid #b87c7c;
    }
    .msg-header {
        color: #7b8496;
        margin-bottom: 1;
    }
    .msg-footer {
        margin-top: 1;
        padding-top: 1;
        border-top: solid #232833;
        color: #7b8496;
    }

    /* Side-by-side compare */
    .compare-grid {
        max-width: 96;
        height: auto;
        margin-bottom: 1;
    }
    .compare-col {
        width: 1fr;
        background: #161920;
        padding: 1 2;
        margin-right: 1;
    }
    .compare-base {
        border-left: solid #b87c7c;
    }
    .compare-hone {
        border-left: solid #74a892;
        margin-right: 0;
    }

    /* Context banner + composer dock */
    #context-banner {
        height: auto;
        background: #172021;
        color: #9ec4b5;
        border-top: solid #262b36;
        padding: 0 3;
        display: none;
    }
    #context-banner.visible {
        display: block;
    }
    #composer {
        height: 5;
        padding: 1 3;
        background: #161920;
        border-top: solid #262b36;
        align: left middle;
    }
    #prompt-input {
        width: 1fr;
        height: 3;
        background: #111318;
        color: #d8dee9;
        border: solid #2a303c;
        margin-right: 1;
    }
    #prompt-input:focus {
        border: solid #6f8ba6;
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
        background: #161920;
        border-left: solid #262b36;
        padding: 1 2;
    }
    #inspector-title {
        text-style: bold;
        color: #d8dee9;
        margin-bottom: 1;
        padding-bottom: 1;
        border-bottom: solid #262b36;
    }
    #inspector-hero {
        background: #13161c;
        border: solid #242934;
        padding: 1 2;
        margin-bottom: 1;
    }
    #inspector-body {
        color: #9aa4b6;
    }

    Footer {
        background: #161920;
        color: #7b8496;
    }
    """

    BINDINGS = [
        Binding("ctrl+o", "switch_model", "Models", show=True),
        Binding("ctrl+n", "new_session", "New chat", show=True),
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
        self._used_models: set[str] = set()
        self._unloaded_on_exit = False

        models_to_open = initial_models or ["llama3.2:1b"]
        for idx, m in enumerate(models_to_open):
            sess = self._create_session_obj(model=m, mode=initial_mode, title=f"Chat {idx + 1}")
            self.sessions[sess.session_id] = sess
            self.session_order.append(sess.session_id)
            self._used_models.add(m)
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
            yield Button("llama3.2:1b ▾", id="btn-model-pick")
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

    def on_unmount(self) -> None:
        self.unload_all_models()

    def unload_all_models(self) -> None:
        """Unload any models loaded during this TUI session from Ollama memory."""
        if self._unloaded_on_exit:
            return
        self._unloaded_on_exit = True
        models = set(self._used_models) | {s.model for s in self.sessions.values()}
        for model_name in models:
            self.probe_client.unload_model(model_name)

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
        mode_color = {"hone": "#74a892", "baseline": "#c2a36b", "compare": "#7c9bb8"}[sess.mode]
        busy_tag = "   [#c2a36b]verifying…[/]" if sess.busy else ""
        self.query_one("#topbar-session", Static).update(
            f"[bold #d8dee9]{sess.title}[/]   [{mode_color}]{MODE_LABELS[sess.mode]}[/]{busy_tag}"
        )
        self.query_one("#btn-model-pick", Button).label = f"{sess.model} ▾"
        if self.available_models:
            ol = f"[#74a892]●[/] [#7b8496]{len(self.available_models)} models[/]"
        else:
            ol = "[#c2a36b]○[/] [#7b8496]Ollama offline[/]"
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
                    f"[bold #d8dee9]{sess.title}[/] on [#74a892]{sess.model}[/] ({MODE_DESCRIPTIONS[sess.mode]})",
                    classes="welcome-title",
                )
            )
            welcome.mount(
                Static(
                    "Ask anything below, click the model pill above or press Ctrl+O to switch models, "
                    "or try one of these checks:",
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
                card.mount(Static(f"[bold #7c9bb8]You[/]   [#7b8496]{entry.timestamp}[/]", classes="msg-header"))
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
                    speaker = "[bold #7b8496]Baseline[/]" if is_base else "[bold #74a892]HoneLM[/]"
                    badge = self._format_result_badge(res)
                    card.mount(
                        Static(f"{speaker}  [#7b8496]{sess.model}[/]   {badge}   [#7b8496]{entry.timestamp}[/]", classes="msg-header")
                    )
                else:
                    card.mount(Static(f"[bold #74a892]HoneLM[/]  [#7b8496]{sess.model}[/]", classes="msg-header"))
                card.mount(Markdown(entry.text))
                if res:
                    checks_txt = ", ".join(res.checks)
                    card.mount(
                        Static(
                            f"Route: [#7c9bb8]{res.task_type}[/]   "
                            f"Calls: {res.llm_calls}   "
                            f"Tokens: {res.total_tokens}   "
                            f"{res.latency_ms / 1000.0:.2f}s\n"
                            f"[#5c6578]{checks_txt}[/]",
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
                left.mount(Static(f"[bold #b87c7c]Raw model[/]   [#7b8496]{b_meta}[/]", classes="msg-header"))
                left.mount(Markdown(b_res.answer if b_res else "(no response)"))

                h_badge = self._format_result_badge(h_res) if h_res else ""
                h_meta = (
                    f"{h_res.total_tokens} tok, {h_res.latency_ms / 1000.0:.2f}s"
                    if h_res
                    else ""
                )
                right.mount(
                    Static(f"[bold #74a892]HoneLM[/]   {h_badge}   [#7b8496]{h_meta}[/]", classes="msg-header")
                )
                right.mount(Markdown(h_res.answer if h_res else "(no response)"))

            elif entry.role == "system":
                card = Vertical(classes="msg-card msg-system")
                scroll.mount(card)
                card.mount(Markdown(entry.text))

            elif entry.role == "error":
                card = Vertical(classes="msg-card msg-error")
                scroll.mount(card)
                card.mount(Static(f"[bold #b87c7c]Request failed[/]   [#7b8496]{entry.timestamp}[/]", classes="msg-header"))
                card.mount(Static(entry.text))

        if sess.busy:
            loading = Vertical(classes="msg-card msg-system")
            scroll.mount(loading)
            loading.mount(Static(f"[#c2a36b]Running {MODE_LABELS[sess.mode]} verification on {sess.model}…[/]"))

        scroll.scroll_end(animate=False)

    def _render_inspector(self) -> None:
        sess = self.active_session
        hero = self.query_one("#inspector-hero", Static)
        body = self.query_one("#inspector-body", Static)

        verified_results = [e.result for e in sess.entries if e.result is not None]
        if not verified_results:
            hero.update("[bold #d8dee9]Ready[/]\n[#7b8496]Send a prompt to inspect confidence, route, and checks.[/]")
            body.update(
                f"[#7b8496]Active model[/]  {sess.model}\n"
                f"[#7b8496]Mode[/]          {MODE_LABELS[sess.mode]}\n"
                f"[#7b8496]Context[/]       {'Attached' if sess.context else 'None'}\n\n"
                "[#5c6578]Tip: Compare mode runs raw 1-pass alongside HoneLM so you can spot prevented errors.[/]"
            )
            return

        last = verified_results[-1]
        pct = int(round(last.confidence * 100))
        filled = max(0, min(18, round(last.confidence * 18)))
        if last.abstained:
            accent = "#c2a36b"
            status_note = "Abstained safely instead of guessing"
        elif last.task_type == "baseline":
            accent = "#7b8496"
            status_note = "Unverified raw single-pass output"
        elif pct >= 75:
            accent = "#74a892"
            status_note = "Verified across consistency checks"
        else:
            accent = "#c2a36b"
            status_note = "Lower agreement across sampled paths"

        bar = f"[{accent}]{'━' * filled}[/][#262b36]{'─' * (18 - filled)}[/]"
        hero.update(
            f"[bold {accent}]{pct}%[/]  [#7b8496]HoneScore[/]\n"
            f"{bar}\n"
            f"[#b7c0d0]{status_note}[/]"
        )

        avg_conf = sum(r.confidence for r in verified_results) / len(verified_results)
        abstained_cnt = sum(1 for r in verified_results if r.abstained)
        total_tok = sum(r.total_tokens for r in verified_results)
        checks_lines = "\n".join(f"[#74a892]•[/] {c}" for c in last.checks)

        body.update(
            f"[bold #d8dee9]Latest turn[/]\n"
            f"[#7b8496]Route[/]      [#7c9bb8]{last.task_type}[/]\n"
            f"[#7b8496]Paths[/]      {last.paths_sampled} sampled ({last.llm_calls} calls)\n"
            f"[#7b8496]Compute[/]    {last.total_tokens} tok in {last.latency_ms / 1000.0:.2f}s\n\n"
            f"[bold #d8dee9]Checks run[/]\n{checks_lines}\n\n"
            f"[bold #d8dee9]Session totals[/]\n"
            f"[#7b8496]Turns[/]      {sess.turn_count}\n"
            f"[#7b8496]Avg score[/]  {avg_conf * 100:.0f}%\n"
            f"[#7b8496]Abstained[/]  {abstained_cnt}\n"
            f"[#7b8496]Tokens[/]     {total_tok}"
        )

    @staticmethod
    def _format_result_badge(res: HoneResult) -> str:
        pct = int(round(res.confidence * 100))
        if res.abstained:
            return f"[#c2a36b]Abstained ({pct}%)[/]"
        if res.task_type == "baseline":
            return "[#7b8496]Raw 1-pass[/]"
        color = "#74a892" if pct >= 75 else "#c2a36b"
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
            self._used_models.add(model_name)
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

    @on(Button.Pressed, "#btn-model-pick")
    @on(Button.Pressed, "#btn-side-model")
    def action_switch_model(self) -> None:
        def _after(choice: tuple[str, SessionMode] | None) -> None:
            if not choice:
                return
            model_name, mode = choice
            sess = self.active_session
            sess.model = model_name
            sess.mode = mode
            self._used_models.add(model_name)
            if sess.entries:
                sess.entries.append(
                    ChatEntry(role="system", text=f"Updated chat to `{model_name}` in **{MODE_LABELS[mode]}** mode.")
                )
            self._render_all()
            self.query_one("#prompt-input", Input).focus()

        self.push_screen(
            NewSessionModal(
                heading=f"Select model for {self.active_session.title}",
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
        self._render_all()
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
            self._used_models.add(model_name)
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
            self._used_models.add(arg)
            sess.entries.append(ChatEntry(role="system", text=f"Switched model to `{arg}`."))
            self._render_all()
            return

        if cmd == "/unload":
            target = arg or sess.model
            ok = self.probe_client.unload_model(target)
            msg = f"Unloaded `{target}` from Ollama memory." if ok else f"Could not unload `{target}`."
            sess.entries.append(ChatEntry(role="system", text=msg))
            self._render_chat()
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

        self._used_models.add(sess.model)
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
    """Launch the HoneLM multi-session Textual TUI and unload models on exit."""
    app = HoneTUI(initial_models=models, base_url=base_url, initial_mode=mode)
    atexit.register(app.unload_all_models)

    def _handle_sig(_signum: int, _frame: object) -> None:
        app.unload_all_models()
        raise SystemExit(0)

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_sig)
            except (OSError, ValueError):
                pass

    try:
        app.run()
    finally:
        app.unload_all_models()
    return 0
