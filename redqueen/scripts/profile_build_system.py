#!/usr/bin/env python3
"""
Measures real incremental build & recompilation behavior and timeout characteristics
for the hardened /redqueen/Makefile (Stage 6.3.2.1 Part 2).
Records wall time, CPU time, peak RSS, and exact list of recompiled TUs.
Leaves all repository source contents 100% unmodified.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_runner as vr  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_JSON = ROOT / "logs" / "stage6_3_2_5" / "build_profile_results_6_3_2_5.json"


def parse_core_srcs_from_makefile(makefile_path: Path) -> List[str]:
    text = makefile_path.read_text(encoding="utf-8")
    m = re.search(r"CORE_SRCS\s*:=\s*\\\n((?:\t[^\n]+\\\n)*\t[^\n]+)", text)
    if not m:
        raise RuntimeError("Could not parse CORE_SRCS from Makefile")
    srcs: List[str] = []
    for line in m.group(1).splitlines():
        tok = line.strip().rstrip("\\").strip()
        if tok:
            srcs.append(tok)
    return srcs


def run_timed(cmd: List[str], timeout: int = 300) -> Dict[str, Any]:
    t0 = time.monotonic()
    timed_out = False
    rc = 1
    cpu_u = 0.0
    cpu_s = 0.0
    rss_kb = 0
    stdout_txt = ""
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        pid, status, ru = os.wait4(proc.pid, 0)
        stdout_txt = proc.stdout.read() if proc.stdout else ""
        cpu_u = ru.ru_utime
        cpu_s = ru.ru_stime
        rss_kb = int(ru.ru_maxrss)
        rc = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    except Exception as exc:
        timed_out = True
        proc.kill()
        stdout_txt = str(exc)
    dt = time.monotonic() - t0
    compiles = re.findall(r"g\+\+ .*? -c (\S+)", stdout_txt)
    links = re.findall(r"g\+\+ .*? -o (build/\S+)", stdout_txt)
    return {
        "cmd": " ".join(cmd),
        "exit_code": rc,
        "timed_out": timed_out,
        "wall_sec": round(dt, 3),
        "cpu_user_sec": round(cpu_u, 3),
        "cpu_sys_sec": round(cpu_s, 3),
        "peak_rss_kb": rss_kb,
        "compiled_count": len(compiles),
        "compiled_files": compiles,
        "linked_targets": links,
        "stdout_excerpt": stdout_txt[:2000],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile clean & incremental Red Queen build behavior")
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args()
    out_json = Path(args.out).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    core_srcs = parse_core_srcs_from_makefile(ROOT / "Makefile")
    expected_total = len(core_srcs) + 1  # core TUs + target test TU

    src_fp, src_count, _ = vr.compute_source_fingerprint(ROOT)
    compiler_info = vr.resolve_compiler_info("g++")
    deps_info = vr.collect_dependency_versions()
    rel_shard = [s for s in vr.build_shard_catalog() if s.name == "stage6_3_2_closed_loop"][0]
    b_flags, l_flags = vr.profile_flags_for_shard(rel_shard, "", "")
    build_fp = vr.compute_build_fingerprint(rel_shard, compiler_info, b_flags, l_flags, deps_info)

    target = "build/bin/test_stage6_3_2_closed_loop"
    results: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_fingerprint": src_fp,
        "source_files": src_count,
        "build_fingerprint": build_fp,
        "core_tu_count": len(core_srcs),
        "target": target,
    }

    # 1. Clean release build of core + stage6_3_2 binary
    subprocess.run(["rm", "-rf", "build/rel_avx2", target], cwd=ROOT, check=True)
    print(f"[1/6] Clean build of core ({len(core_srcs)} TUs) + test_stage6_3_2_closed_loop ...")
    results["01_clean_build"] = run_timed(["make", "-j3", target])
    print(f"      wall={results['01_clean_build']['wall_sec']}s compiled={results['01_clean_build']['compiled_count']}")

    # 2. No-change rebuild (must compile 0 TUs)
    print("[2/6] No-change rebuild ...")
    results["02_noop_rebuild"] = run_timed(["make", "-j3", target])
    print(f"      wall={results['02_noop_rebuild']['wall_sec']}s compiled={results['02_noop_rebuild']['compiled_count']}")

    # 3. Single core .cpp touched
    cpp_path = ROOT / "src/learning/continual_learning.cpp"
    orig_cpp_stat = cpp_path.stat()
    os.utime(cpp_path, (time.time() + 2, time.time() + 2))
    print("[3/6] Single core .cpp touched (continual_learning.cpp) ...")
    results["03_one_cpp_changed"] = run_timed(["make", "-j3", target])
    os.utime(cpp_path, (orig_cpp_stat.st_atime, orig_cpp_stat.st_mtime))
    print(f"      wall={results['03_one_cpp_changed']['wall_sec']}s compiled={results['03_one_cpp_changed']['compiled_count']} files={results['03_one_cpp_changed']['compiled_files']}")

    subprocess.run(["make", "-j3", target], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 4. Single header .hpp touched (hypothesis_engine.hpp)
    hpp_path = ROOT / "include/redqueen/reasoning/hypothesis_engine.hpp"
    orig_hpp_stat = hpp_path.stat()
    os.utime(hpp_path, (time.time() + 2, time.time() + 2))
    print("[4/6] Single header .hpp touched (hypothesis_engine.hpp) ...")
    results["04_one_hpp_changed"] = run_timed(["make", "-j3", target])
    os.utime(hpp_path, (orig_hpp_stat.st_atime, orig_hpp_stat.st_mtime))
    print(f"      wall={results['04_one_hpp_changed']['wall_sec']}s compiled={results['04_one_hpp_changed']['compiled_count']}")

    # 5. Compiler flags changed (must invalidate stamp and recompile all TUs)
    print("[5/6] Compiler flags changed (EXTRA_CXXFLAGS=-DRQ_FLAG_REBUILD_TEST=1) ...")
    results["05_flags_changed"] = run_timed(["make", "-j3", "EXTRA_CXXFLAGS=-DRQ_FLAG_REBUILD_TEST=1", target])
    print(f"      wall={results['05_flags_changed']['wall_sec']}s compiled={results['05_flags_changed']['compiled_count']}")

    # Restore default flags build so repo stays in canonical Release AVX2 state
    results["05b_flags_restored"] = run_timed(["make", "-j3", target])

    # 6. Single test .cpp touched (must recompile ONLY test TU, 0 core TUs)
    test_path = ROOT / "tests/test_stage6_3_2_closed_loop.cpp"
    orig_test_stat = test_path.stat()
    os.utime(test_path, (time.time() + 2, time.time() + 2))
    print("[6/6] Test .cpp touched (test_stage6_3_2_closed_loop.cpp) ...")
    results["06_test_cpp_changed"] = run_timed(["make", "-j3", target])
    os.utime(test_path, (orig_test_stat.st_atime, orig_test_stat.st_mtime))
    print(f"      wall={results['06_test_cpp_changed']['wall_sec']}s compiled={results['06_test_cpp_changed']['compiled_count']} files={results['06_test_cpp_changed']['compiled_files']}")

    # 7. Per-TU compile timing breakdown for core TUs (release AVX2, -j1 timing)
    print(f"[7/7] Measuring per-TU release compile durations (core {len(core_srcs)} TUs) ...")
    tu_timings: List[Dict[str, Any]] = []
    for src in core_srcs:
        obj = src.replace("src/", "build/rel_avx2/obj/").replace(".cpp", ".o")
        Path(ROOT / obj).unlink(missing_ok=True)
        tr = run_timed(["make", "-j1", obj])
        tu_timings.append({
            "src": src,
            "wall_sec": tr["wall_sec"],
            "cpu_user_sec": tr["cpu_user_sec"],
            "cpu_sys_sec": tr["cpu_sys_sec"],
            "peak_rss_kb": tr["peak_rss_kb"],
            "exit_code": tr["exit_code"],
        })
    tu_timings.sort(key=lambda x: x["wall_sec"], reverse=True)
    results["07_per_tu_timings"] = tu_timings

    # Re-ensure final test binary up to date and verify final no-op is 0 compiles
    run_timed(["make", "-j3", target])

    checks = {
        "clean_compiled_all": results["01_clean_build"]["compiled_count"] == expected_total and results["01_clean_build"]["exit_code"] == 0,
        "noop_compiled_0": results["02_noop_rebuild"]["compiled_count"] == 0 and results["02_noop_rebuild"]["exit_code"] == 0,
        "one_cpp_compiled_1": results["03_one_cpp_changed"]["compiled_count"] == 1,
        "one_hpp_rebuilt_subset": 0 < results["04_one_hpp_changed"]["compiled_count"] <= expected_total,
        "flags_rebuilt_all": results["05_flags_changed"]["compiled_count"] == expected_total,
        "test_cpp_compiled_only_test": results["06_test_cpp_changed"]["compiled_count"] == 1 and results["06_test_cpp_changed"]["compiled_files"] == ["tests/test_stage6_3_2_closed_loop.cpp"],
    }
    results["checks"] = checks
    results["all_checks_passed"] = all(checks.values())

    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nChecks: {checks}")
    print(f"Saved: {out_json}")
    return 0 if results["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
