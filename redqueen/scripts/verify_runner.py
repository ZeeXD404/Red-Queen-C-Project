#!/usr/bin/env python3
"""
Red Queen C Project — Stage 6.3.2 Reproducible Sharded Verification Runner.

Features:
  - Per-shard build + execution timeouts (zero silent hangs)
  - Incremental state persistence to logs/verification_manifest.json after every shard
  - --resume mode skips shards already PASS at identical source & flag fingerprints
  - Isolated AVX2 release, scalar (-mno-avx2), and ASan+UBSan+LSan targets
  - Captures per-shard build/run logs under logs/verify_shards/
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "logs" / "verification_manifest.json"
SHARD_LOG_DIR = ROOT / "logs" / "verify_shards"


@dataclasses.dataclass(frozen=True)
class ShardSpec:
    name: str
    suite: str
    make_build: str
    binary: str
    run_cmd: List[str]
    env: Dict[str, str]
    build_timeout_sec: int = 240
    run_timeout_sec: int = 120
    post_cmd: Optional[List[str]] = None
    allow_known_nonblocking_fail: bool = False


SAN_ENV = {
    "ASAN_OPTIONS": "detect_leaks=1:symbolize=1",
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}


def build_shard_catalog() -> List[ShardSpec]:
    shards: List[ShardSpec] = []

    def add_rel(name: str, suite: str, binary: str, timeout: int = 90,
                post_cmd: Optional[List[str]] = None, nonblocking: bool = False) -> None:
        shards.append(ShardSpec(
            name=name,
            suite=suite,
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env={},
            build_timeout_sec=240,
            run_timeout_sec=timeout,
            post_cmd=post_cmd,
            allow_known_nonblocking_fail=nonblocking,
        ))

    def add_scalar(name: str, binary: str, timeout: int = 90) -> None:
        shards.append(ShardSpec(
            name=name,
            suite="scalar",
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env={},
            build_timeout_sec=240,
            run_timeout_sec=timeout,
        ))

    def add_san(name: str, binary: str, timeout: int = 180) -> None:
        shards.append(ShardSpec(
            name=name,
            suite="sanitize",
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env=dict(SAN_ENV),
            build_timeout_sec=300,
            run_timeout_sec=timeout,
        ))

    # Unit & core stage shards
    for n, b in [
        ("unit_stage1_math", "build/bin/test_stage1_math"),
        ("unit_stage1_reliability", "build/bin/test_stage1_reliability"),
        ("unit_stage2_contracts", "build/bin/test_stage2_contracts"),
        ("unit_stage3_neural", "build/bin/test_stage3_neural"),
        ("unit_exp_stage3_lab", "build/bin/exp_stage3_lab"),
        ("unit_stage4_memory", "build/bin/test_stage4_memory"),
        ("unit_stage5_reasoning", "build/bin/test_stage5_reasoning"),
        ("unit_stage6_simulation", "build/bin/test_stage6_simulation"),
        ("unit_stage8_integration", "build/bin/test_stage8_integration"),
        ("unit_v2_adaptive", "build/bin/test_v2_adaptive"),
        ("unit_diagnostics", "build/bin/test_diagnostics"),
        ("unit_stage2_3_regressions", "build/bin/test_stage2_3_regressions"),
    ]:
        add_rel(n, "unit", b, timeout=90)

    # Stage 6.1 / 6.2 shards
    for n, b in [
        ("stage6_1_active_memory", "build/bin/test_stage6_1_active_memory"),
        ("stage6_1_hardening", "build/bin/test_stage6_1_hardening"),
        ("stage6_2_continual_learning", "build/bin/test_stage6_2_continual_learning"),
        ("stage6_2_integrity_repair", "build/bin/test_stage6_2_integrity_repair"),
    ]:
        add_rel(n, "stage6", b, timeout=120)

    # Stage 6.3 / 6.3.1 / 6.3.2 shards
    add_rel("stage6_3_reasoning", "stage6_3", "build/bin/test_stage6_3_reasoning", timeout=90)
    add_rel("stage6_3_1_hardening", "stage6_3", "build/bin/test_stage6_3_1_hardening", timeout=120)
    add_rel("stage6_3_2_closed_loop", "stage6_3_2", "build/bin/test_stage6_3_2_closed_loop", timeout=90)

    # Scalar (-mno-avx2) shards
    for n, b in [
        ("scalar_stage1_math", "build/bin/test_stage1_math_scalar"),
        ("scalar_stage1_reliability", "build/bin/test_stage1_reliability_scalar"),
        ("scalar_v2_adaptive", "build/bin/test_v2_adaptive_scalar"),
        ("scalar_stage6_1_active_memory", "build/bin/test_stage6_1_active_memory_scalar"),
        ("scalar_stage6_1_hardening", "build/bin/test_stage6_1_hardening_scalar"),
        ("scalar_stage6_2_continual_learning", "build/bin/test_stage6_2_continual_learning_scalar"),
        ("scalar_stage6_2_integrity_repair", "build/bin/test_stage6_2_integrity_repair_scalar"),
        ("scalar_stage6_3_reasoning", "build/bin/test_stage6_3_reasoning_scalar"),
        ("scalar_stage6_3_1_hardening", "build/bin/test_stage6_3_1_hardening_scalar"),
        ("scalar_stage6_3_2_closed_loop", "build/bin/test_stage6_3_2_closed_loop_scalar"),
    ]:
        add_scalar(n, b, timeout=120)

    # ASan+UBSan+LSan shards (9 binaries, bounded compile parallelism)
    for n, b, to in [
        ("san_stage1_reliability", "build/bin/test_stage1_reliability_san", 180),
        ("san_v2_adaptive", "build/bin/test_v2_adaptive_san", 180),
        ("san_stage6_1_active_memory", "build/bin/test_stage6_1_active_memory_san", 180),
        ("san_stage6_1_hardening", "build/bin/test_stage6_1_hardening_san", 320),
        ("san_stage6_2_continual_learning", "build/bin/test_stage6_2_continual_learning_san", 180),
        ("san_stage6_2_integrity_repair", "build/bin/test_stage6_2_integrity_repair_san", 180),
        ("san_stage6_3_reasoning", "build/bin/test_stage6_3_reasoning_san", 180),
        ("san_stage6_3_1_hardening", "build/bin/test_stage6_3_1_hardening_san", 180),
        ("san_stage6_3_2_closed_loop", "build/bin/test_stage6_3_2_closed_loop_san", 180),
    ]:
        add_san(n, b, timeout=to)

    # Research / Experiment shards
    add_rel("exp_red_queen_lab", "experiments", "build/bin/red_queen_lab", timeout=120,
            post_cmd=["python3", "scripts/verify_lab_logs.py"])
    add_rel("exp_stage11_audit", "experiments", "build/bin/stage11_cognitive_audit", timeout=120,
            post_cmd=["python3", "scripts/verify_lab_logs.py", "--stage11"], nonblocking=True)
    add_rel("exp_reengineering_lab", "experiments", "build/bin/reengineering_lab", timeout=120,
            nonblocking=True)
    add_rel("exp_open_ended_eval", "experiments", "build/bin/open_ended_eval", timeout=120)
    add_rel("exp_open_ended_discovery", "experiments", "build/bin/open_ended_discovery_suite", timeout=150)
    add_rel("exp_invention_lab", "experiments", "build/bin/invention_and_emergence_lab", timeout=150)
    add_rel("exp_iter2_audit", "experiments", "build/bin/iter2_reliability_audit", timeout=150)
    add_rel("exp_gen12", "experiments", "build/bin/generalization_suite_12cat", timeout=180,
            post_cmd=["python3", "scripts/verify_lab_logs.py", "--gen12"])

    return shards


def compute_source_fingerprint() -> tuple[str, int]:
    h = hashlib.sha256()
    files: List[Path] = []
    for sub in ("include", "src", "tests", "experiments"):
        p = ROOT / sub
        if p.exists():
            files.extend(p.rglob("*.hpp"))
            files.extend(p.rglob("*.cpp"))
    mk = ROOT / "Makefile"
    if mk.exists():
        files.append(mk)
    files = sorted(set(files))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16], len(files)


def compute_sha256(path: Path) -> str:
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_compiler_version() -> str:
    try:
        out = subprocess.check_output(["g++", "--version"], cwd=ROOT, text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception as exc:
        return f"unknown ({exc})"


def load_manifest() -> Dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"shards": {}}


def save_manifest(data: Dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def select_shards(catalog: List[ShardSpec], suite: str, explicit: Optional[str]) -> List[ShardSpec]:
    if explicit:
        wanted = {x.strip() for x in explicit.split(",") if x.strip()}
        return [s for s in catalog if s.name in wanted]
    if suite == "unit":
        return [s for s in catalog if s.suite == "unit"]
    if suite == "stage6":
        return [s for s in catalog if s.suite == "stage6"]
    if suite == "stage6_3":
        return [s for s in catalog if s.suite in ("stage6_3", "stage6_3_2")]
    if suite == "stage6_3_2":
        return [s for s in catalog if s.suite == "stage6_3_2"]
    if suite == "regression":
        return [s for s in catalog if s.suite in ("unit", "stage6", "stage6_3", "stage6_3_2")]
    if suite == "scalar":
        return [s for s in catalog if s.suite == "scalar"]
    if suite == "sanitize":
        return [s for s in catalog if s.suite == "sanitize"]
    if suite == "experiments":
        return [s for s in catalog if s.suite == "experiments"]
    if suite == "all":
        return [s for s in catalog if s.suite != "experiments"]
    if suite == "full_with_experiments":
        return list(catalog)
    raise ValueError(f"Unknown suite: {suite}")


def run_step(cmd: List[str], env_extra: Dict[str, str], timeout: int, log_handle) -> tuple[int, float, bool]:
    env = os.environ.copy()
    env.update(env_extra)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        dt = time.monotonic() - t0
        log_handle.write(f"$ {' '.join(cmd)}\n")
        log_handle.write(proc.stdout or "")
        log_handle.write(f"\n[exit={proc.returncode} elapsed={dt:.2f}s]\n\n")
        return proc.returncode, dt, False
    except subprocess.TimeoutExpired as exc:
        dt = time.monotonic() - t0
        log_handle.write(f"$ {' '.join(cmd)}\n")
        if exc.stdout:
            out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
            log_handle.write(out_txt)
        log_handle.write(f"\n[TIMEOUT after {timeout}s elapsed={dt:.2f}s]\n\n")
        return 124, dt, True


def main() -> int:
    parser = argparse.ArgumentParser(description="Red Queen modular verification runner")
    parser.add_argument(
        "--suite",
        default="regression",
        choices=[
            "unit", "stage6", "stage6_3", "stage6_3_2", "regression",
            "scalar", "sanitize", "experiments", "all", "full_with_experiments",
        ],
    )
    parser.add_argument("--shards", default=None, help="Comma-separated shard names")
    parser.add_argument("--resume", action="store_true", help="Skip already-PASS shards matching fingerprint")
    parser.add_argument("--rel-jobs", type=int, default=3)
    parser.add_argument("--san-jobs", type=int, default=2)
    args = parser.parse_args()

    catalog = build_shard_catalog()
    selected = select_shards(catalog, args.suite, args.shards)
    if not selected:
        print("No matching shards selected.", file=sys.stderr)
        return 2

    src_fp, src_count = compute_source_fingerprint()
    readme_sha = compute_sha256(ROOT / "README.md")
    compiler_ver = get_compiler_version()

    manifest = load_manifest()
    manifest["source_fingerprint"] = src_fp
    manifest["source_files"] = src_count
    manifest["readme_sha256"] = readme_sha
    manifest["compiler"] = compiler_ver
    manifest["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    shards_map: Dict[str, Dict] = manifest.setdefault("shards", {})

    SHARD_LOG_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0

    print(f"=== Red Queen Verification Runner (suite={args.suite}, shards={len(selected)}, "
          f"fp={src_fp}, files={src_count}) ===")
    for idx, sh in enumerate(selected, 1):
        prev = shards_map.get(sh.name)
        bin_exists = (ROOT / sh.binary).exists()
        if args.resume and prev and prev.get("status") == "PASS" and \
           prev.get("source_fingerprint") == src_fp and bin_exists:
            print(f"[{idx}/{len(selected)}] SKIP (PASS cached) {sh.name}")
            continue

        jobs = args.san_jobs if sh.suite == "sanitize" else args.rel_jobs
        log_path = SHARD_LOG_DIR / f"{sh.name}.log"
        t_total0 = time.monotonic()

        with log_path.open("w", encoding="utf-8") as lf:
            b_rc, b_dt, b_to = run_step(
                ["make", f"-j{jobs}", f"REL_JOBS={args.rel_jobs}", f"SAN_JOBS={args.san_jobs}", sh.make_build],
                sh.env,
                sh.build_timeout_sec,
                lf,
            )
            r_rc, r_dt, r_to = (0, 0.0, False)
            p_rc, p_dt, p_to = (0, 0.0, False)
            if b_rc == 0 and not b_to:
                r_rc, r_dt, r_to = run_step(sh.run_cmd, sh.env, sh.run_timeout_sec, lf)
                if r_rc == 0 and not r_to and sh.post_cmd:
                    p_rc, p_dt, p_to = run_step(sh.post_cmd, sh.env, 90, lf)

        timed_out = b_to or r_to or p_to
        rc = b_rc if (b_rc != 0 or b_to) else (r_rc if (r_rc != 0 or r_to) else p_rc)
        status = "TIMEOUT" if timed_out else ("PASS" if rc == 0 else "FAIL")
        total_dt = time.monotonic() - t_total0

        shards_map[sh.name] = {
            "suite": sh.suite,
            "binary": sh.binary,
            "status": status,
            "exit_code": rc,
            "timed_out": timed_out,
            "build_sec": round(b_dt, 3),
            "run_sec": round(r_dt + p_dt, 3),
            "total_sec": round(total_dt, 3),
            "source_fingerprint": src_fp,
            "log_file": log_path.relative_to(ROOT).as_posix(),
            "nonblocking": sh.allow_known_nonblocking_fail,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        manifest["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save_manifest(manifest)

        tag = status if not (status != "PASS" and sh.allow_known_nonblocking_fail) else f"{status} (recorded-baseline)"
        print(f"[{idx}/{len(selected)}] {tag:22s} {sh.name:36s} build={b_dt:5.1f}s run={r_dt+p_dt:5.1f}s")
        if status != "PASS" and not sh.allow_known_nonblocking_fail:
            failures += 1

    print(f"Manifest saved: {MANIFEST_PATH.relative_to(ROOT).as_posix()} (failures={failures})")
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
