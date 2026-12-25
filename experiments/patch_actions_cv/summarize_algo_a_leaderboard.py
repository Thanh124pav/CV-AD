"""Aggregate all Algorithm A E2E benchmark results into a ranked leaderboard (Markdown, JSON, W&B Table)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.e2e_metrics import init_wandb_run
from src.utils.io import dump_json


def _extract_row(payload: dict, split: str) -> dict:
    s = payload[split]
    m = s["metrics"]
    d = s["paired_vs_clean"]
    return {
        "method": payload["method_name"],
        "family": payload.get("family", "unknown"),
        "stage": payload.get("selected_stage", "-"),
        "quality_ooc_pct": round(m["quality_ooc_acc"] * 100.0, 2),
        "delta_quality_pp": round(d["delta_quality_ooc_pp"]["mean"], 3),
        "ooc_pct": round(m["ooc_acc"] * 100.0, 2),
        "native_pct": round(m["native_acc"] * 100.0, 2),
        "delta_native_pp": round(d["delta_native_pp"]["mean"], 3),
        "top1_regret_pdms": round(m["top1_regret_pdms"], 3),
        "delta_regret_pdms": round(d["delta_top1_regret_pdms"]["mean"], 3),
        "selected_pdms": round(m["selected_oracle_pdms"], 3),
        "delta_selected_pdms": round(d["delta_selected_pdms"]["mean"], 3),
        "top1_invalid_pct": round(m["top1_invalid_rate"] * 100.0, 2),
        "top1_near_best_pct": round(m["top1_near_best_rate"] * 100.0, 2),
        "inference_ms": round(m.get("inference_ms", 0.0), 1),
        "joint_gate": bool(s["joint_e2e_gate_pass"]),
        "e2e_score": round(s["e2e_composite_score"], 3),
    }


def _render_md_table(rows: List[dict], title: str) -> str:
    lines = [
        f"## {title}",
        "",
        "| Rank | Method | Family | Quality OOC (%) | ΔQual (pp) | Top-1 Regret | ΔRegret | Top-1 PDMS | ΔPDMS | Invalid (%) | Near-Best (%) | Native (%) | Gate | E2E Score | ms/scene |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for rank, r in enumerate(rows, 1):
        gate_str = "PASS" if r["joint_gate"] else "FAIL"
        lines.append(
            f"| {rank} | `{r['method']}` | {r['family']} | {r['quality_ooc_pct']:.2f} | "
            f"{r['delta_quality_pp']:+.3f} | {r['top1_regret_pdms']:.3f} | {r['delta_regret_pdms']:+.3f} | "
            f"{r['selected_pdms']:.3f} | {r['delta_selected_pdms']:+.3f} | {r['top1_invalid_pct']:.2f} | "
            f"{r['top1_near_best_pct']:.1f} | {r['native_pct']:.2f} | {gate_str} | {r['e2e_score']:+.3f} | {r['inference_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "cv-ad-visual-interactions"))
    parser.add_argument("--wandb-group", default="algo_a_e2e_benchmark")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    files = sorted(args.suite_dir.rglob("e2e_result.json"))
    if not files:
        raise FileNotFoundError(f"No e2e_result.json files found under {args.suite_dir}")

    payloads = [json.loads(p.read_text()) for p in files]
    val_rows = [_extract_row(p, "val") for p in payloads]
    test_rows = [_extract_row(p, "test") for p in payloads]

    # Sort non-oracle methods by (joint_gate desc, e2e_score desc); keep oracle at top for reference
    def _sort_key(r: dict):
        is_oracle = 1 if r["family"] == "oracle" else 0
        return (-is_oracle, -int(r["joint_gate"]), -r["e2e_score"])

    val_rows.sort(key=_sort_key)
    test_rows.sort(key=_sort_key)

    learned_test = [r for r in test_rows if r["family"] not in ("oracle", "baseline")]
    best_algo = learned_test[0] if learned_test else test_rows[0]

    md = "\n\n".join([
        "# Algorithm A — End-to-End Trajectory Scorer Leaderboard",
        f"**Best Learned Algorithm A (on Held-Out Test):** `{best_algo['method']}` "
        f"(ΔQuality = `{best_algo['delta_quality_pp']:+.3f} pp`, "
        f"ΔTop-1 Regret = `{best_algo['delta_regret_pdms']:+.3f}` PDMS, "
        f"ΔTop-1 PDMS = `{best_algo['delta_selected_pdms']:+.3f}`, "
        f"Joint Gate = `{'PASS' if best_algo['joint_gate'] else 'FAIL'}`)",
        _render_md_table(test_rows, "Held-Out Test Split"),
        _render_md_table(val_rows, "Validation Split"),
    ]) + "\n"

    (args.suite_dir / "LEADERBOARD.md").write_text(md)
    dump_json(args.suite_dir / "leaderboard.json", {"best_test": best_algo, "val": val_rows, "test": test_rows})
    print(md, flush=True)

    wb = init_wandb_run(
        enabled=not args.no_wandb,
        project=args.wandb_project,
        name="leaderboard_summary",
        group=args.wandb_group,
        config={"suite_dir": str(args.suite_dir), "n_methods": len(payloads)},
        tags=["algo_a", "leaderboard", "e2e_drivor"],
        project_root=PROJECT_ROOT,
    )
    if wb is not None:
        import wandb
        cols = list(test_rows[0].keys())
        wb.log({
            "leaderboard/test": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in test_rows]),
            "leaderboard/val": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in val_rows]),
            "best_algo/delta_quality_pp": best_algo["delta_quality_pp"],
            "best_algo/delta_regret_pdms": best_algo["delta_regret_pdms"],
            "best_algo/delta_selected_pdms": best_algo["delta_selected_pdms"],
            "best_algo/e2e_score": best_algo["e2e_score"],
        })
        wb.summary["best_algorithm_a"] = best_algo["method"]
        wb.finish()


if __name__ == "__main__":
    main()
