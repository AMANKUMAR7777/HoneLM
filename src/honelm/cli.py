"""CLI entry point for HoneLM."""

from __future__ import annotations

import argparse
import json
import sys

from honelm.client import OllamaClient
from honelm.engine import HoneEngine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="honelm", description="HoneLM verification engine CLI")
    parser.add_argument("prompt", help="Prompt to send to the model")
    parser.add_argument("--model", default="llama3.2:1b", help="Ollama model tag")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama server URL")
    parser.add_argument("--context", default=None, help="Optional grounding context")
    parser.add_argument("--baseline", action="store_true", help="Run single-pass baseline instead of HoneLM")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full HoneResult as JSON")
    args = parser.parse_args(argv)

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
