"""CLI entry point for HoneLM (multi-session TUI launcher + single-shot CLI)."""

from __future__ import annotations

import argparse
import json
import sys

from honelm.client import OllamaClient
from honelm.engine import HoneEngine


def _build_ask_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="honelm ask", description="Single-shot HoneLM query")
    p.add_argument("prompt", help="Prompt to send to the model")
    p.add_argument("--model", default="llama3.2:1b", help="Ollama model tag")
    p.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama server URL")
    p.add_argument("--context", default=None, help="Optional grounding context")
    p.add_argument("--baseline", action="store_true", help="Run single-pass baseline instead of HoneLM")
    p.add_argument("--json", action="store_true", dest="as_json", help="Print full HoneResult as JSON")
    return p


def _build_tui_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="honelm run",
        description="Launch HoneLM multi-session TUI with one or more chat sessions",
    )
    p.add_argument(
        "models",
        nargs="*",
        default=["llama3.2:1b"],
        help="One or more model tags to open as concurrent sessions (default: llama3.2:1b)",
    )
    p.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama server URL")
    p.add_argument(
        "--mode",
        choices=["hone", "baseline", "compare"],
        default="hone",
        help="Initial session mode",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Subcommands: `honelm` (no args), `honelm run ...`, `honelm tui ...` -> launch TUI
    if not args_list or args_list[0] in ("run", "tui"):
        sub_args = args_list[1:] if args_list else []
        parsed = _build_tui_parser().parse_args(sub_args)
        from honelm.tui import launch_tui

        return launch_tui(
            models=parsed.models or ["llama3.2:1b"],
            base_url=parsed.base_url,
            mode=parsed.mode,
        )

    # `honelm ask "<prompt>" ...` or legacy `honelm "<prompt>" ...`
    ask_args = args_list[1:] if args_list[0] == "ask" else args_list
    args = _build_ask_parser().parse_args(ask_args)

    client = OllamaClient(model=args.model, base_url=args.base_url)
    engine = HoneEngine(client)
    result = (
        engine.baseline(args.prompt)
        if args.baseline
        else engine.generate(args.prompt, context=args.context)
    )

    if args.as_json:
        print(json.dumps(result.__dict__, indent=2, default=str))
    else:
        print(result.answer)
        print(
            f"\n[HoneLM | route={result.task_type} | conf={result.confidence:.2f} | "
            f"abstained={result.abstained} | calls={result.llm_calls} | {result.latency_ms:.0f}ms]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
