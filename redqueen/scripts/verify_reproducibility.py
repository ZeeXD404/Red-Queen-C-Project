#!/usr/bin/env python3
"""
Part 4 & Part 2 Reproducibility, Binary Identity & Real Timeout Recovery Suite.
Produces logs/stage6_3_2_hardening/reproducibility_results.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "logs" / "stage6_3_2_hardening"
OUT_JSON = OUT_DIR / "reproducibility_results.json"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def run_bin(bin_rel: str) -> Dict[str, Any]:
    t0 = time.monotonic()
    cp = subprocess.run([f"./{bin_rel}"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    dt = time.monotonic() - t0
    metrics_path = ROOT / "logs" / "stage6_3_2_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    return {
        "rc": cp.returncode,
        "wall_sec": round(dt, 4),
        "stdout_sha256": hashlib.sha256(cp.stdout.encode("utf-8")).hexdigest(),
        "stdout_lines": len(cp.stdout.splitlines()),
        "metrics": metrics,
        "stdout": cp.stdout,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "make", "-j3",
            "build/bin/test_stage6_3_2_closed_loop",
            "build/scalar/bin/test_stage6_3_2_closed_loop",
            "build/debug_avx2/bin/test_stage6_3_2_closed_loop",
            "build/bin/stage6_3_2_causal_ablation",
            "build/bin/test_stage1_math",
        ],
        cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
    )
    res: Dict[str, Any] = {}

    # 1. Repeated execution determinism across Release AVX2, Scalar, and Debug
    bins = {
        "release_avx2": "build/bin/test_stage6_3_2_closed_loop",
        "scalar_mno_avx2": "build/scalar/bin/test_stage6_3_2_closed_loop",
        "debug_o0_g3": "build/debug_avx2/bin/test_stage6_3_2_closed_loop",
    }
    rep_exec: Dict[str, Any] = {}
    for mode, brel in bins.items():
        bpath = ROOT / brel
        r1 = run_bin(brel)
        r2 = run_bin(brel)
        rep_exec[mode] = {
            "binary": brel,
            "binary_sha256": sha256_file(bpath),
            "run1_rc": r1["rc"],
            "run2_rc": r2["rc"],
            "run1_sec": r1["wall_sec"],
            "run2_sec": r2["wall_sec"],
            "run1_stdout_sha256": r1["stdout_sha256"],
            "run2_stdout_sha256": r2["stdout_sha256"],
            "bitwise_stdout_equal": r1["stdout_sha256"] == r2["stdout_sha256"],
            "metrics_equal": r1["metrics"] == r2["metrics"],
            "metrics": r1["metrics"],
        }
    res["repeated_execution_modes"] = rep_exec

    # Compare AVX2 vs Scalar vs Debug numerical agreement
    m_avx = rep_exec["release_avx2"]["metrics"]
    m_sca = rep_exec["scalar_mno_avx2"]["metrics"]
    m_dbg = rep_exec["debug_o0_g3"]["metrics"]
    metric_keys = [
        "cl01_reason_mse_sum", "cl01_baseline_mse_sum",
        "cl01_max_pred_delta_l2", "cl01_max_gain_delta_l2",
        "cl04_shift_mse", "cl04_adapted_mse",
    ]
    cross_mode_deltas = {}
    for k in metric_keys:
        v_avx = float(m_avx.get(k, 0.0))
        v_sca = float(m_sca.get(k, 0.0))
        v_dbg = float(m_dbg.get(k, 0.0))
        cross_mode_deltas[k] = {
            "avx2": v_avx,
            "scalar": v_sca,
            "debug": v_dbg,
            "abs_diff_avx2_vs_scalar": abs(v_avx - v_sca),
            "abs_diff_avx2_vs_debug": abs(v_avx - v_dbg),
            "stdout_identical_avx2_vs_scalar": rep_exec["release_avx2"]["run1_stdout_sha256"] == rep_exec["scalar_mno_avx2"]["run1_stdout_sha256"],
            "stdout_identical_avx2_vs_debug": rep_exec["release_avx2"]["run1_stdout_sha256"] == rep_exec["debug_o0_g3"]["run1_stdout_sha256"],
        }
    res["cross_mode_comparison"] = cross_mode_deltas

    # 2. Same-seed multi-arm ablation determinism (2 independent runs on seed 632201)
    ab_bin = "./build/bin/stage6_3_2_causal_ablation"
    ab_runs = []
    for suf in ("_det_r1", "_det_r2"):
        t0 = time.monotonic()
        cp = subprocess.run(
            [ab_bin, "--split", "confirmatory", "--seeds", "632201", "--out-suffix", suf],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180,
        )
        dt = time.monotonic() - t0
        raw_p = OUT_DIR / f"causal_ablation_raw{suf}.json"
        raw_obj = json.loads(raw_p.read_text(encoding="utf-8"))
        # Strip OS timing/RSS jitter for deterministic algorithmic state comparison
        rows_norm = [{k: v for k, v in r.items() if k not in ("runtime_ms", "os_rss_kb_end")} for r in raw_obj["rows"]]
        ab_runs.append({
            "rc": cp.returncode,
            "wall_sec": round(dt, 3),
            "rows_sha256_excl_time_rss": hashlib.sha256(json.dumps(rows_norm, sort_keys=True).encode()).hexdigest(),
        })
        raw_p.unlink(missing_ok=True)
    res["causal_ablation_same_seed_determinism"] = {
        "seed": 632201,
        "arms": 12,
        "excluded_os_fields": ["runtime_ms", "os_rss_kb_end"],
        "r1_hash": ab_runs[0]["rows_sha256_excl_time_rss"],
        "r2_hash": ab_runs[1]["rows_sha256_excl_time_rss"],
        "bitwise_identical_metrics": ab_runs[0]["rows_sha256_excl_time_rss"] == ab_runs[1]["rows_sha256_excl_time_rss"],
    }

    # 3. Clean rebuild binary identity check (clean stage1_math & stage6_3_2_closed_loop binary hash)
    # Only rebuild a lightweight object directory to preserve cached builds or test build reproducibility on test_stage1_math
    b_math = ROOT / "build/bin/test_stage1_math"
    h_before = sha256_file(b_math)
    subprocess.run(["rm", "-f", str(b_math), "build/rel_avx2/obj/tests/test_stage1_math.o", "build/rel_avx2/obj/math/linalg.o"], cwd=ROOT, check=True)
    subprocess.run(["make", "-j2", "build/bin/test_stage1_math"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    h_after = sha256_file(b_math)
    res["clean_rebuild_binary_identity"] = {
        "binary": "build/bin/test_stage1_math",
        "hash_before_clean_rebuild": h_before,
        "hash_after_clean_rebuild": h_after,
        "bitwise_identical_binary": h_before == h_after,
    }

    # 4. Real Red Queen shard forced TIMEOUT -> recovery via verify_runner.py
    with tempfile.TemporaryDirectory(prefix="rq_real_to_") as td:
        tp = Path(td)
        to_manifest = tp / "manifest_to.json"
        to_logdir = tp / "logs_to"
        # Force 1s run timeout on stage6_1_hardening (takes ~36s normally) -> must TIMEOUT cleanly & kill child
        cp_to = subprocess.run(
            [
                sys.executable, "scripts/verify_runner.py",
                "--suite", "stage6",
                "--shards", "stage6_1_hardening",
                "--override-run-timeout", "1",
                "--manifest", str(to_manifest),
                "--log-dir", str(to_logdir),
            ],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
        )
        m_to = json.loads(to_manifest.read_text(encoding="utf-8"))
        rec_to = m_to["shards"]["stage6_1_hardening"]
        # Second attempt: --resume with same 1s timeout must NOT skip TIMEOUT
        cp_to2 = subprocess.run(
            [
                sys.executable, "scripts/verify_runner.py",
                "--suite", "stage6",
                "--shards", "stage6_1_hardening",
                "--override-run-timeout", "1",
                "--resume",
                "--manifest", str(to_manifest),
                "--log-dir", str(to_logdir),
            ],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
        )
        m_to2 = json.loads(to_manifest.read_text(encoding="utf-8"))
        rec_to2 = m_to2["shards"]["stage6_1_hardening"]
        # Third attempt: restore default timeout (120s) with --resume -> reruns & PASSes
        cp_ok = subprocess.run(
            [
                sys.executable, "scripts/verify_runner.py",
                "--suite", "stage6",
                "--shards", "stage6_1_hardening",
                "--resume",
                "--manifest", str(to_manifest),
                "--log-dir", str(to_logdir),
            ],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180,
        )
        m_ok = json.loads(to_manifest.read_text(encoding="utf-8"))
        rec_ok = m_ok["shards"]["stage6_1_hardening"]
        res["real_shard_timeout_recovery"] = {
            "shard": "stage6_1_hardening",
            "attempt1_status": rec_to["status"],
            "attempt1_exit_code": rec_to["exit_code"],
            "attempt1_run_sec": rec_to["run_sec"],
            "attempt2_status": rec_to2["status"],
            "attempt2_resume_reason": rec_to2["resume_reason"],
            "attempt3_status": rec_ok["status"],
            "attempt3_resume_reason": rec_ok["resume_reason"],
            "attempt3_run_sec": rec_ok["run_sec"],
            "history_len": len(m_ok["history"]),
            "passed": (
                rec_to["status"] == "TIMEOUT"
                and rec_to2["status"] == "TIMEOUT"
                and rec_to2["resume_reason"] == "prior_status_TIMEOUT"
                and rec_ok["status"] == "PASS"
                and len(m_ok["history"]) == 3
            ),
        }

    # Summarize pass criteria
    res["summary_checks"] = {
        "avx2_repeated_bitwise": rep_exec["release_avx2"]["bitwise_stdout_equal"],
        "scalar_repeated_bitwise": rep_exec["scalar_mno_avx2"]["bitwise_stdout_equal"],
        "debug_repeated_bitwise": rep_exec["debug_o0_g3"]["bitwise_stdout_equal"],
        "causal_ablation_same_seed_bitwise": res["causal_ablation_same_seed_determinism"]["bitwise_identical_metrics"],
        "clean_rebuild_binary_identical": res["clean_rebuild_binary_identity"]["bitwise_identical_binary"],
        "real_shard_timeout_recovery_passed": res["real_shard_timeout_recovery"]["passed"],
    }

    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res["summary_checks"], indent=2))
    print("Cross-mode metrics diff (AVX2 vs Scalar vs Debug):")
    for k, v in cross_mode_deltas.items():
        print(f"  {k}: diff_scalar={v['abs_diff_avx2_vs_scalar']:.2e}, diff_debug={v['abs_diff_avx2_vs_debug']:.2e}, stdout_avx_eq_scalar={v['stdout_identical_avx2_vs_scalar']}")
    print("Real shard timeout recovery:", res["real_shard_timeout_recovery"])
    return 0 if all(res["summary_checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
