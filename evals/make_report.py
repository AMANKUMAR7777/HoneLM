"""Generate visual charts and Markdown benchmark report from latest_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

PILLAR_LABELS = {
    "math_logic": "Math & Logic",
    "grounded_qa": "Grounded QA\n& Abstention",
    "factual_hallucination": "Factuality &\nFalse-Premise",
    "structured_json": "Structured JSON\n& Constraints",
}


def generate_chart(summary: dict, out_png: Path) -> None:
    pillars = list(summary["pillars"].keys())
    labels = [PILLAR_LABELS.get(p, p) for p in pillars]
    base_acc = [summary["pillars"][p]["baseline_acc_pct"] for p in pillars]
    hone_acc = [summary["pillars"][p]["honelm_acc_pct"] for p in pillars]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Left: Per-pillar Accuracy
    x = range(len(pillars))
    w = 0.36
    b1 = ax1.bar([i - w / 2 for i in x], base_acc, width=w, label="Baseline (1-pass)", color="#64748b")
    b2 = ax1.bar([i + w / 2 for i in x], hone_acc, width=w, label="HoneLM", color="#10b981")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, color="#f8fafc")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Accuracy (%)", color="#e2e8f0")
    ax1.set_title(f"Accuracy by Pillar ({summary['model']})", color="#f8fafc", fontweight="bold")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    ax1.grid(axis="y", color="#334155", alpha=0.5, linestyle="--")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=8,
            )

    # Right: Overall Error Rate & Hallucination Count
    metrics = ["Overall Error\nRate (%)", "Hallucination\nCount"]
    base_vals = [summary["baseline_error_rate_pct"], summary["baseline_hallucinations"]]
    hone_vals = [summary["honelm_error_rate_pct"], summary["honelm_hallucinations"]]

    x2 = [0, 1]
    r1 = ax2.bar([i - w / 2 for i in x2], base_vals, width=w, label="Baseline (1-pass)", color="#ef4444")
    r2 = ax2.bar([i + w / 2 for i in x2], hone_vals, width=w, label="HoneLM", color="#38bdf8")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, color="#f8fafc")
    max_y = max(max(base_vals), max(hone_vals), 10) * 1.25
    ax2.set_ylim(0, max_y)
    ax2.set_title(
        f"Errors (-{summary['relative_error_reduction_pct']:.1f}%) & Hallucinations (-{summary['relative_hallucination_reduction_pct']:.1f}%)",
        color="#f8fafc",
        fontweight="bold",
    )
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    ax2.grid(axis="y", color="#334155", alpha=0.5, linestyle="--")

    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}%" if bar.get_x() < 0.5 else f"{int(h)}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + max_y * 0.02,
                lbl,
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=9,
            )

    plt.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_markdown(payload: dict, out_md: Path) -> None:
    s = payload["summary"]
    cases = payload["cases"]

    lines: list[str] = [
        f"# HoneLM Benchmark Report — `{s['model']}`",
        "",
        f"Evaluated on **{s['total_cases']} deterministic test cases** across 4 small-LLM failure pillars (Baseline single-pass greedy vs. HoneLM verification-first pipeline).",
        "",
        "![HoneLM vs Baseline Comparison](benchmark_comparison.png)",
        "",
        "## Headline Results",
        "",
        "| Metric | Baseline (1-Pass) | HoneLM | Delta / Reduction |",
        "|---|---:|---:|---:|",
        f"| **Overall Accuracy** | {s['baseline_accuracy_pct']:.1f}% | **{s['honelm_accuracy_pct']:.1f}%** | **+{s['accuracy_gain_pp']:.1f} pp** |",
        f"| **Overall Error Rate** | {s['baseline_error_rate_pct']:.1f}% | **{s['honelm_error_rate_pct']:.1f}%** | **-{s['relative_error_reduction_pct']:.1f}% relative error reduction** |",
        f"| **Hallucinations (Total)** | {s['baseline_hallucinations']} | **{s['honelm_hallucinations']}** | **-{s['relative_hallucination_reduction_pct']:.1f}% relative hallucination reduction** |",
        f"| **Avg Latency / Query** | {s['avg_baseline_latency_ms']:.0f} ms | {s['avg_honelm_latency_ms']:.0f} ms | Verification compute overhead |",
        "",
        "## Per-Pillar Breakdown",
        "",
        "| Pillar | Cases | Baseline Acc | HoneLM Acc | Relative Error Reduction | Baseline Hallucinations | HoneLM Hallucinations |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for p, st in s["pillars"].items():
        name = PILLAR_LABELS.get(p, p).replace("\n", " ")
        lines.append(
            f"| {name} | {st['total']} | {st['baseline_pass']}/{st['total']} ({st['baseline_acc_pct']:.1f}%) | "
            f"**{st['honelm_pass']}/{st['total']} ({st['honelm_acc_pct']:.1f}%)** | "
            f"**{st['relative_error_reduction_pct']:.1f}%** | {st['baseline_hallucinations']} | {st['honelm_hallucinations']} |"
        )

    wins = [c for c in cases if not c["baseline"]["passed"] and c["honelm"]["passed"]]
    regressions = [c for c in cases if c["baseline"]["passed"] and not c["honelm"]["passed"]]

    lines.extend([
        "",
        f"## Notable Fixes ({len(wins)} cases flipped from FAIL to PASS)",
        "",
    ])
    for c in wins[:8]:
        b_ans = c["baseline"]["answer"].replace("\n", " ")[:140]
        h_ans = c["honelm"]["answer"].replace("\n", " ")[:140]
        lines.append(f"- **`{c['case_id']}` ({c['pillar']})**: {c['prompt'][:100]}...")
        lines.append(f"  - *Baseline (FAIL — {c['baseline']['reason']})*: `{b_ans}`")
        lines.append(f"  - *HoneLM (PASS — conf={c['honelm']['confidence']:.2f})*: `{h_ans}`")

    if regressions:
        lines.extend([
            "",
            f"## Regressions ({len(regressions)} cases flipped from PASS to FAIL)",
            "",
        ])
        for c in regressions:
            lines.append(f"- **`{c['case_id']}` ({c['pillar']})**: {c['prompt'][:100]}...")
            lines.append(f"  - *HoneLM reason*: `{c['honelm']['reason']}`")

    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    results_path = REPORTS_DIR / "latest_results.json"
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    generate_chart(payload["summary"], REPORTS_DIR / "benchmark_comparison.png")
    generate_markdown(payload, REPORTS_DIR / "BENCHMARK_REPORT.md")
    print("Generated benchmark_comparison.png and BENCHMARK_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
