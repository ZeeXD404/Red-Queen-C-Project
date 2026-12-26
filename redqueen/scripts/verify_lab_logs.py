#!/usr/bin/env python3
"""External Python 3.11 stdlib verification auditor for PROYEK RED QUEEN logs.

Note: Cognitive core is 100% native C++20; this script checks log schema,
completeness, finite numeric bounds, exact reproducibility, and tracked zero-leak
invariants. It does NOT independently prove scientific interpretation.
"""

import csv
import json
import math
import pathlib
import sys


def audit_stage7(root: pathlib.Path) -> int:
    report_path = root / "logs" / "red_queen_lab_report.json"
    curves_path = root / "logs" / "red_queen_lab_curves.csv"

    if not report_path.exists() or not curves_path.exists():
        print(f"[AUDIT FAIL] Missing lab output files in {root / 'logs'}", file=sys.stderr)
        return 1

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    categories = report.get("categories", [])
    if len(categories) != 10:
        print(f"[AUDIT FAIL] Expected 10 categories, found {len(categories)}", file=sys.stderr)
        return 1

    required_fields = [
        "id", "name", "subsystem", "config", "condition",
        "baseline_metric", "final_metric", "prediction_error",
        "unseen_generalization", "ablation_metric", "compute_ms",
        "peak_tracked_bytes", "os_vm_rss_kb", "passed"
    ]

    for cat in categories:
        for field in required_fields:
            if field not in cat:
                print(f"[AUDIT FAIL] Missing field {field} in {cat.get('id')}", file=sys.stderr)
                return 1
        for num_field in [
            "baseline_metric", "final_metric", "prediction_error",
            "unseen_generalization", "ablation_metric", "compute_ms"
        ]:
            val = float(cat[num_field])
            if not math.isfinite(val):
                print(f"[AUDIT FAIL] Non-finite {num_field} in {cat['id']}", file=sys.stderr)
                return 1
        if not cat["passed"]:
            print(f"[AUDIT FAIL] Category failed: {cat['id']} ({cat.get('notes')})", file=sys.stderr)
            return 1

    repro = report.get("reproducibility", {})
    if not repro.get("exact_bit_identical_rerun") or not repro.get("multi_seed_pass"):
        print(f"[AUDIT FAIL] Reproducibility check failed: {repro}", file=sys.stderr)
        return 1

    mem = report.get("memory_summary", {})
    if mem.get("tracked_live_bytes", -1) != 0:
        print(f"[AUDIT FAIL] Tracked AlignedBuffer leak detected: {mem}", file=sys.stderr)
        return 1

    with curves_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    curve_cats = {r["category_id"] for r in rows}
    if len(curve_cats) != 10 or len(rows) < 40:
        print(f"[AUDIT FAIL] Incomplete curves CSV: cats={len(curve_cats)}, rows={len(rows)}", file=sys.stderr)
        return 1

    fp = report.get("fingerprint", {})
    src_hash = fp.get("source_hash", "missing")
    total_ms = sum(float(c["compute_ms"]) for c in categories)
    print(
        f"[AUDIT PASS] All 10 categories verified ({len(rows)} curve points, "
        f"total compute={total_ms:.2f} ms, peak_tracked_aligned={mem['tracked_peak_bytes']/1024:.1f} KB, "
        f"VmRSS={mem['os_vm_rss_kb']} KB, tracked_aligned_live_bytes=0 (excludes STL heap), "
        f"source_hash={src_hash}, exact_repro=True)"
    )
    return 0


def audit_stage11(root: pathlib.Path) -> int:
    report_path = root / "logs" / "stage11_cognitive_report.json"
    curves_path = root / "logs" / "stage11_cognitive_curves.csv"

    if not report_path.exists() or not curves_path.exists():
        print(f"[AUDIT FAIL] Missing Stage 11 output files in {root / 'logs'}", file=sys.stderr)
        return 1

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    exps = report.get("experiments", [])
    if len(exps) != 8:
        print(f"[AUDIT FAIL] Expected 8 Stage 11 experiments, found {len(exps)}", file=sys.stderr)
        return 1

    req = [
        "id", "pillar", "condition", "primary_metric", "baseline_metric",
        "ablation_metric", "unseen_score", "compute_ms", "passed"
    ]
    for exp in exps:
        for field in req:
            if field not in exp:
                print(f"[AUDIT FAIL] Missing field {field} in {exp.get('id')}", file=sys.stderr)
                return 1
        for nf in ["primary_metric", "baseline_metric", "ablation_metric", "unseen_score", "compute_ms"]:
            if not math.isfinite(float(exp[nf])):
                print(f"[AUDIT FAIL] Non-finite {nf} in {exp['id']}", file=sys.stderr)
                return 1
        if not exp["passed"]:
            print(f"[AUDIT FAIL] Stage 11 failed: {exp['id']} ({exp.get('notes')})", file=sys.stderr)
            return 1

    repro = report.get("reproducibility", {})
    if not repro.get("exact_bit_identical_rerun") or not repro.get("multi_seed_pass"):
        print(f"[AUDIT FAIL] Stage 11 reproducibility check failed: {repro}", file=sys.stderr)
        return 1

    mem = report.get("memory_summary", {})
    if mem.get("tracked_live_bytes", -1) != 0:
        print(f"[AUDIT FAIL] Stage 11 tracked AlignedBuffer leak detected: {mem}", file=sys.stderr)
        return 1

    with curves_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len({r["experiment_id"] for r in rows}) != 8:
        print("[AUDIT FAIL] Incomplete Stage 11 curves CSV", file=sys.stderr)
        return 1

    fp = report.get("fingerprint", {})
    src_hash = fp.get("source_hash", "missing")
    total_ms = sum(float(e["compute_ms"]) for e in exps)
    print(
        f"[STAGE 11 AUDIT PASS] All 8 cognitive pillars verified ({len(rows)} curve points, "
        f"total compute={total_ms:.2f} ms, peak_tracked_aligned={mem['tracked_peak_bytes']/1024:.1f} KB, "
        f"VmRSS={mem['os_vm_rss_kb']} KB, tracked_aligned_live_bytes=0 (excludes STL heap), "
        f"source_hash={src_hash}, exact_repro=True)"
    )
    return 0


def audit_gen12(root: pathlib.Path) -> int:
    report_path = root / "logs" / "generalization_12cat_report.json"
    curves_path = root / "logs" / "generalization_12cat_curves.csv"

    if not report_path.exists() or not curves_path.exists():
        print(f"[AUDIT FAIL] Missing gen12 output files in {root / 'logs'}", file=sys.stderr)
        return 1

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    cats = report.get("categories", [])
    if len(cats) != 12:
        print(f"[AUDIT FAIL] Expected 12 categories, found {len(cats)}", file=sys.stderr)
        return 1

    for c in cats:
        if c.get("seeds", 0) < 10:
            print(f"[AUDIT FAIL] Insufficient seeds in {c.get('id')}: {c.get('seeds')}", file=sys.stderr)
            return 1
        for nf in ["full_mean", "full_std", "ablation_mean", "baseline_mean", "compute_ms", "pass_rate"]:
            if not math.isfinite(float(c[nf])):
                print(f"[AUDIT FAIL] Non-finite {nf} in {c.get('id')}", file=sys.stderr)
                return 1
        if not c.get("passed"):
            print(f"[AUDIT FAIL] Gen12 category failed: {c.get('id')} ({c.get('notes')})", file=sys.stderr)
            return 1

    if not report.get("exact_bit_identical_rerun"):
        print("[AUDIT FAIL] Gen12 exact bit-identical rerun failed", file=sys.stderr)
        return 1
    mem = report.get("memory_summary", {})
    if mem.get("tracked_live_bytes", -1) != 0:
        print(f"[AUDIT FAIL] Gen12 tracked AlignedBuffer leak detected: {mem}", file=sys.stderr)
        return 1

    with curves_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len({r["category_id"] for r in rows}) != 12 or len(rows) < 120:
        print(f"[AUDIT FAIL] Incomplete gen12 CSV curves: rows={len(rows)}", file=sys.stderr)
        return 1

    fp = report.get("fingerprint", {})
    print(
        f"[GEN12 AUDIT PASS] All 12 generalization categories verified ({len(rows)} seed runs, "
        f"tracked_aligned_live_bytes=0, source_hash={fp.get('source_hash', 'missing')})"
    )
    return 0


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    if "--stage11" in sys.argv[1:]:
        return audit_stage11(root)
    if "--gen12" in sys.argv[1:]:
        return audit_gen12(root)
    return audit_stage7(root)


if __name__ == "__main__":
    raise SystemExit(main())
