#!/usr/bin/env python3
"""Merges the 5 sharded 12-arm ablation JSON files into unified raw + statistical summary JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "logs" / "stage6_3_2_hardening"
SHARDS = [
    "causal_ablation_raw_exp_a.json",
    "causal_ablation_raw_exp_b.json",
    "causal_ablation_raw_conf_a.json",
    "causal_ablation_raw_conf_b.json",
    "causal_ablation_raw_conf_c.json",
]

METRICS = [
    "clean_mse", "clean_mae", "shift_initial_mse", "shift_adapted_mse",
    "ood_mse", "vsa_wm_mse", "clean_decision_change_rate",
    "action_diff_vs_full", "pred_diff_vs_full", "conflict_defer_rate",
    "ood_defer_rate", "noise_defer_rate", "brier_score", "ece_10bin",
    "false_confidence_rate", "abstention_rate_hazard", "abstention_rate_clean",
    "coverage", "selective_risk", "hyp_generated", "hyp_active", "hyp_rejected",
    "hyp_revised", "mean_indep_evidence", "conflict_detected_count",
    "runtime_ms", "tracked_bytes_end", "os_rss_kb_end", "branches_expanded",
]

PAIRED_METRICS = [
    "clean_mse", "shift_adapted_mse", "vsa_wm_mse", "brier_score",
    "ece_10bin", "abstention_rate_hazard", "abstention_rate_clean",
    "selective_risk", "runtime_ms",
]


def stats(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0}
    mu = sum(vals) / n
    var = sum((x - mu) ** 2 for x in vals) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    # Use Student-t critical value (two-tailed alpha=0.05) for n=5 (2.776) and n=10 (2.262)
    t_crit = 2.776 if n == 5 else (2.262 if n == 10 else 1.96)
    ci95 = (t_crit * sd / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mu, 6),
        "std": round(sd, 6),
        "ci95": round(ci95, 6),
        "ci95_low": round(mu - ci95, 6),
        "ci95_high": round(mu + ci95, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def paired_stats(diffs: List[float]) -> Dict[str, Any]:
    base = stats(diffs)
    n = len(diffs)
    sd = base["std"]
    mu = base["mean"]
    t_stat = (mu / (sd / math.sqrt(n))) if (n > 1 and sd > 1e-12) else 0.0
    cohen_d = (mu / sd) if sd > 1e-12 else 0.0
    pos = sum(1 for d in diffs if d > 1e-9)
    neg = sum(1 for d in diffs if d < -1e-9)
    zero = n - pos - neg
    return {
        **base,
        "t_stat": round(t_stat, 4),
        "cohen_d": round(cohen_d, 4),
        "wins_arm_lower": neg,
        "wins_full_lower": pos,
        "ties": zero,
    }


def main() -> int:
    rows: List[Dict[str, Any]] = []
    exp_seeds: List[int] = []
    conf_seeds: List[int] = []
    for fn in SHARDS:
        data = json.loads((DIR / fn).read_text(encoding="utf-8"))
        for r in data["rows"]:
            rows.append(r)
            if r["split"] == "exploratory" and r["seed"] not in exp_seeds:
                exp_seeds.append(r["seed"])
            if r["split"] == "confirmatory" and r["seed"] not in conf_seeds:
                conf_seeds.append(r["seed"])

    exp_seeds.sort()
    conf_seeds.sort()
    arms = list(dict.fromkeys(r["arm"] for r in rows))

    merged_raw = {
        "experiment": "stage6_3_2_causal_ablation_12arms",
        "arms_count": len(arms),
        "exploratory_seeds": exp_seeds,
        "confirmatory_seeds": conf_seeds,
        "total_rows": len(rows),
        "rows": rows,
    }
    (DIR / "causal_ablation_raw.json").write_text(json.dumps(merged_raw, indent=2) + "\n", encoding="utf-8")

    summary: Dict[str, Any] = {
        "experiment": "stage6_3_2_causal_ablation_summary",
        "exploratory_n": len(exp_seeds),
        "confirmatory_n": len(conf_seeds),
        "arms": arms,
        "splits": {},
    }

    for sp in ("exploratory", "confirmatory"):
        sp_rows = [r for r in rows if r["split"] == sp]
        full_by_seed = {r["seed"]: r for r in sp_rows if r["arm"] == "A_full"}
        sp_out: Dict[str, Any] = {}
        for arm in arms:
            arm_rows = [r for r in sp_rows if r["arm"] == arm]
            arm_obj: Dict[str, Any] = {"metrics": {}, "paired_delta_vs_A_full": {}}
            for mk in METRICS:
                arm_obj["metrics"][mk] = stats([float(r[mk]) for r in arm_rows])
            for mk in PAIRED_METRICS:
                diffs = [float(r[mk]) - float(full_by_seed[r["seed"]][mk]) for r in arm_rows]
                arm_obj["paired_delta_vs_A_full"][mk] = paired_stats(diffs)
            sp_out[arm] = arm_obj
        summary["splits"][sp] = sp_out

    (DIR / "causal_ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Merged {len(rows)} rows (exploratory={len(exp_seeds)} seeds, confirmatory={len(conf_seeds)} seeds, arms={len(arms)})")
    print("\nConfirmatory Summary (n=10 paired seeds, mean ± 95% CI):")
    print(f"{'Arm':22s} {'CleanMSE':>10s} {'ShiftMSE':>10s} {'VsaWmMSE':>10s} {'PredDiff':>9s} {'ActDiff':>9s} {'HazAbst':>8s} {'Brier':>8s} {'ECE':>8s} {'TimeMs':>8s}")
    cs = summary["splits"]["confirmatory"]
    for arm in arms:
        m = cs[arm]["metrics"]
        print(f"{arm:22s} {m['clean_mse']['mean']:10.4f} {m['shift_adapted_mse']['mean']:10.4f} "
              f"{m['vsa_wm_mse']['mean']:10.4f} {m['pred_diff_vs_full']['mean']:9.4f} "
              f"{m['action_diff_vs_full']['mean']:9.4f} {m['abstention_rate_hazard']['mean']:8.4f} "
              f"{m['brier_score']['mean']:8.4f} {m['ece_10bin']['mean']:8.4f} {m['runtime_ms']['mean']:8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
