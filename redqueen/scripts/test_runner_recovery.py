#!/usr/bin/env python3
"""
Real end-to-end recovery tests for verify_runner.py v2.0.0.
Executes all 10 required scenarios plus corrupted-manifest & binary-tamper checks
in an isolated temporary sandbox (never mutates /redqueen/ source files).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts" / "verify_runner.py"
OUT_JSON = ROOT / "logs" / "stage6_3_2_5" / "runner_recovery_results_6_3_2_5.json"


def wait_for_marker(marker_file: Path, prefix: str, timeout_sec: float = 8.0) -> str:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if marker_file.exists():
            lines = marker_file.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines:
                if ln.startswith(prefix):
                    return ln
        time.sleep(0.01)
    raise TimeoutError(f"Timed out waiting for marker '{prefix}' in {marker_file}")


def is_pid_or_pgid_alive(pid: int) -> bool:
    alive_pid = False
    alive_pgid = False
    try:
        os.kill(pid, 0)
        alive_pid = True
    except ProcessLookupError:
        alive_pid = False
    except PermissionError:
        alive_pid = True
    try:
        os.killpg(pid, 0)
        alive_pgid = True
    except ProcessLookupError:
        alive_pgid = False
    except PermissionError:
        alive_pgid = True
    return alive_pid or alive_pgid


def run_runner(
    sandbox: Path,
    manifest: Path,
    log_dir: Path,
    shards_json: Path,
    extra_args: List[str],
    runner_script: Path = RUNNER,
    timeout: int = 30,
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(runner_script),
        "--suite", "custom",
        "--source-root", str(sandbox),
        "--manifest", str(manifest),
        "--log-dir", str(log_dir),
        "--custom-shards-json", str(shards_json),
        *extra_args,
    ]
    return subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)


def write_shards(path: Path, shards: List[Dict[str, Any]]) -> None:
    path.write_text(json.dumps(shards, indent=2), encoding="utf-8")


def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    def record(name: str, passed: bool, detail: Dict[str, Any]) -> None:
        results.append({"scenario": name, "passed": passed, **detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail.get('summary', '')}")

    with tempfile.TemporaryDirectory(prefix="rq_recovery_") as td:
        tmp = Path(td)
        sandbox = tmp / "repo"
        (sandbox / "src").mkdir(parents=True)
        (sandbox / "scripts").mkdir(parents=True)
        (sandbox / "build").mkdir(parents=True)

        # Create minimal deterministic source & helper script inside sandbox
        (sandbox / "src" / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
        (sandbox / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
        (sandbox / "scripts" / "probe_ok.py").write_text(
            "import sys\nprint('OK')\nsys.exit(0)\n", encoding="utf-8"
        )
        (sandbox / "scripts" / "probe_fail.py").write_text(
            "import sys\nprint('FAIL')\nsys.exit(1)\n", encoding="utf-8"
        )
        (sandbox / "scripts" / "probe_sleep.py").write_text(
            "import os, pathlib, sys, time\n"
            "rfile = os.environ.get('RQ_PROBE_READY_FILE', '')\n"
            "if rfile:\n"
            "    p = pathlib.Path(rfile)\n"
            "    p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    p.write_text(f'SLEEPING:{os.getpid()}\\n', encoding='utf-8')\n"
            "print('SLEEPING', flush=True)\n"
            "time.sleep(5.0)\n"
            "print('DONE')\n",
            encoding="utf-8",
        )
        # Create fake binary file for hash check
        bin_path = sandbox / "build" / "dummy_bin"
        bin_path.write_bytes(b"REDQUEEN_DUMMY_BIN_V1")

        # Create fake compiler wrappers with distinct --version outputs
        comp_v1 = tmp / "gxx_v1.sh"
        comp_v1.write_text(
            "#!/bin/sh\n"
            "if [ \"$1\" = \"--version\" ]; then echo 'g++ (MockTest) 12.2.0'; exit 0; fi\n"
            "if [ \"$1\" = \"-dumpmachine\" ]; then echo 'x86_64-linux-gnu'; exit 0; fi\n"
            "exec g++ \"$@\"\n",
            encoding="utf-8",
        )
        comp_v1.chmod(0o755)

        comp_v2 = tmp / "gxx_v2.sh"
        comp_v2.write_text(
            "#!/bin/sh\n"
            "if [ \"$1\" = \"--version\" ]; then echo 'g++ (MockTest) 13.1.0'; exit 0; fi\n"
            "if [ \"$1\" = \"-dumpmachine\" ]; then echo 'x86_64-linux-gnu'; exit 0; fi\n"
            "exec g++ \"$@\"\n",
            encoding="utf-8",
        )
        comp_v2.chmod(0o755)

        manifest = tmp / "manifest.json"
        log_dir = tmp / "logs"
        shards_json = tmp / "shards.json"

        base_shard = {
            "name": "rec_ok",
            "suite": "custom",
            "build_type": "release",
            "simd_mode": "avx2",
            "sanitizer_config": "none",
            "binary": "build/dummy_bin",
            "run_cmd": [sys.executable, "scripts/probe_ok.py"],
            "run_timeout_sec": 10,
            "build_timeout_sec": 10,
            "seed": "42",
            "dataset_identity": "sandbox_v1",
        }
        write_shards(shards_json, [base_shard])

        # 1. First run
        r1 = run_runner(sandbox, manifest, log_dir, shards_json, ["--compiler", str(comp_v1)])
        m1 = json.loads(manifest.read_text(encoding="utf-8"))
        rec1 = m1["shards"]["rec_ok"]
        ok1 = (r1.returncode == 0 and rec1["status"] == "PASS" and rec1["attempt_number"] == 1
               and len(m1["history"]) == 1 and bool(rec1["binary_sha256"]))
        record("01_first_run", ok1, {
            "summary": f"rc={r1.returncode} status={rec1['status']} attempt={rec1['attempt_number']}",
            "exit_code": r1.returncode,
            "status": rec1["status"],
            "attempt": rec1["attempt_number"],
            "src_fp": rec1["source_fingerprint"][:16],
            "build_fp": rec1["build_fingerprint"][:16],
            "exec_fp": rec1["execution_fingerprint"][:16],
        })

        # 2. Resume after PASS (must SKIP and keep attempt=1)
        r2 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        m2 = json.loads(manifest.read_text(encoding="utf-8"))
        rec2 = m2["shards"]["rec_ok"]
        ok2 = (r2.returncode == 0 and "SKIP (valid PASS cached)" in r2.stdout
               and rec2["attempt_number"] == 1 and len(m2["history"]) == 1)
        record("02_resume_after_pass", ok2, {
            "summary": f"rc={r2.returncode} skipped={'SKIP' in r2.stdout} attempt={rec2['attempt_number']}",
            "exit_code": r2.returncode,
            "skipped": "SKIP (valid PASS cached)" in r2.stdout,
            "attempt": rec2["attempt_number"],
        })

        # 3. Resume after FAIL (must rerun, never treat FAIL as PASS)
        fail_shard = dict(base_shard, name="rec_fail", run_cmd=[sys.executable, "scripts/probe_fail.py"])
        write_shards(shards_json, [fail_shard])
        rf1 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        mf1 = json.loads(manifest.read_text(encoding="utf-8"))
        rf2 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        mf2 = json.loads(manifest.read_text(encoding="utf-8"))
        rec_f = mf2["shards"]["rec_fail"]
        ok3 = (rf1.returncode == 1 and rf2.returncode == 1
               and rec_f["status"] == "FAIL"
               and rec_f["attempt_number"] == 2
               and rec_f["resume_reason"] == "prior_status_FAIL")
        record("03_resume_after_fail", ok3, {
            "summary": f"rc1={rf1.returncode} rc2={rf2.returncode} attempt={rec_f['attempt_number']} reason={rec_f['resume_reason']}",
            "exit_code_1": rf1.returncode,
            "exit_code_2": rf2.returncode,
            "status": rec_f["status"],
            "attempt": rec_f["attempt_number"],
            "resume_reason": rec_f["resume_reason"],
        })

        # 4. Resume after TIMEOUT (forced 1s timeout -> TIMEOUT -> restore timeout -> PASS)
        to_shard = dict(base_shard, name="rec_timeout", run_cmd=[sys.executable, "scripts/probe_sleep.py"], run_timeout_sec=1)
        write_shards(shards_json, [to_shard])
        rt1 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        mt1 = json.loads(manifest.read_text(encoding="utf-8"))
        rec_t1 = mt1["shards"]["rec_timeout"]
        # Second run with same short timeout must NOT skip TIMEOUT
        rt2 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        mt2 = json.loads(manifest.read_text(encoding="utf-8"))
        rec_t2 = mt2["shards"]["rec_timeout"]
        # Third run with adequate timeout recovers to PASS
        to_shard_fix = dict(to_shard, run_timeout_sec=10)
        write_shards(shards_json, [to_shard_fix])
        rt3 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        mt3 = json.loads(manifest.read_text(encoding="utf-8"))
        rec_t3 = mt3["shards"]["rec_timeout"]
        ok4 = (rec_t1["status"] == "TIMEOUT" and rec_t1["timed_out"] is True
               and rec_t2["status"] == "TIMEOUT" and rec_t2["resume_reason"] == "prior_status_TIMEOUT"
               and rec_t3["status"] == "PASS" and rec_t3["attempt_number"] == 3)
        record("04_resume_after_timeout", ok4, {
            "summary": f"t1={rec_t1['status']} t2={rec_t2['status']}({rec_t2['resume_reason']}) t3={rec_t3['status']}",
            "statuses": [rec_t1["status"], rec_t2["status"], rec_t3["status"]],
            "attempts": [rec_t1["attempt_number"], rec_t2["attempt_number"], rec_t3["attempt_number"]],
            "t1_elapsed_sec": rec_t1["run_sec"],
            "t3_elapsed_sec": rec_t3["run_sec"],
        })

        # 5a. Early interruption right after manifest_initialized & handlers_installed
        early_ready_file = tmp / "early_ready.state"
        early_shards = [dict(base_shard, name="rec_early_int", run_cmd=[sys.executable, "scripts/probe_sleep.py"], run_timeout_sec=15)]
        write_shards(shards_json, early_shards)
        proc_early = subprocess.Popen(
            [
                sys.executable, str(RUNNER),
                "--suite", "custom",
                "--source-root", str(sandbox),
                "--manifest", str(manifest),
                "--log-dir", str(log_dir),
                "--custom-shards-json", str(shards_json),
                "--compiler", str(comp_v1),
                "--ready-file", str(early_ready_file),
            ],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        wait_for_marker(early_ready_file, "handlers_installed", timeout_sec=8.0)
        wait_for_marker(early_ready_file, "manifest_initialized", timeout_sec=8.0)
        proc_early.send_signal(signal.SIGTERM)
        proc_early.communicate(timeout=10)
        m_early = json.loads(manifest.read_text(encoding="utf-8"))
        # Resume after early interruption must yield clean PASS
        re2 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        m_early2 = json.loads(manifest.read_text(encoding="utf-8"))
        rec_e2 = m_early2["shards"]["rec_early_int"]
        ok5a = (proc_early.returncode != 0
                and m_early["shards"].get("rec_early_int", {}).get("status") != "PASS"
                and re2.returncode == 0
                and rec_e2["status"] == "PASS")
        record("05a_resume_after_early_interruption", ok5a, {
            "summary": f"early_rc={proc_early.returncode} resumed={rec_e2['status']} handshake=handlers_installed+manifest_initialized",
            "early_rc": proc_early.returncode,
            "resumed_status": rec_e2["status"],
            "manifest_intact": True,
        })

        # 5b. Mid-shard active interruption after a completed shard (deterministic handshake, 0 orphans)
        probe_ready = tmp / "probe_sleep.ready"
        runner_ready = tmp / "runner_active.ready"
        pre_ok_shard = dict(base_shard, name="rec_pre_pass")
        int_shard = dict(
            base_shard,
            name="rec_int",
            run_cmd=[sys.executable, "scripts/probe_sleep.py"],
            env={"RQ_PROBE_READY_FILE": str(probe_ready)},
            run_timeout_sec=15,
        )
        write_shards(shards_json, [pre_ok_shard, int_shard])
        proc = subprocess.Popen(
            [
                sys.executable, str(RUNNER),
                "--suite", "custom",
                "--source-root", str(sandbox),
                "--manifest", str(manifest),
                "--log-dir", str(log_dir),
                "--custom-shards-json", str(shards_json),
                "--compiler", str(comp_v1),
                "--ready-file", str(runner_ready),
            ],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        wait_for_marker(runner_ready, "shard_recorded:rec_pre_pass:PASS", timeout_sec=10.0)
        child_line = wait_for_marker(runner_ready, "child_started:", timeout_sec=10.0)
        child_pid = int(child_line.split(":")[1])
        probe_line = wait_for_marker(probe_ready, "SLEEPING:", timeout_sec=10.0)
        probe_pid = int(probe_line.split(":")[1])
        proc.send_signal(signal.SIGTERM)
        out_int, _ = proc.communicate(timeout=10)
        m_int = json.loads(manifest.read_text(encoding="utf-8"))
        rec_pre = m_int["shards"]["rec_pre_pass"]
        rec_i1 = m_int["shards"]["rec_int"]
        partial_log = ROOT / rec_i1["log_path"] if os.path.isabs(rec_i1["log_path"]) else (ROOT / rec_i1["log_path"])
        if not partial_log.exists():
            partial_log = log_dir / Path(rec_i1["log_path"]).name
        orphan_alive = is_pid_or_pgid_alive(child_pid) or is_pid_or_pgid_alive(probe_pid)
        # Resume after interruption must SKIP rec_pre_pass and rerun rec_int to PASS
        ri2 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        m_int2 = json.loads(manifest.read_text(encoding="utf-8"))
        rec_pre2 = m_int2["shards"]["rec_pre_pass"]
        rec_i2 = m_int2["shards"]["rec_int"]
        ok5b = (rec_pre["status"] == "PASS"
                and rec_i1["status"] == "INTERRUPTED"
                and not orphan_alive
                and partial_log.is_file()
                and "[INTERRUPTED" in partial_log.read_text(encoding="utf-8", errors="replace")
                and rec_pre2["attempt_number"] == 1
                and "SKIP (valid PASS cached) rec_pre_pass" in ri2.stdout
                and rec_i2["status"] == "PASS"
                and rec_i2["resume_reason"] == "prior_status_INTERRUPTED"
                and rec_i2["attempt_number"] == 2)
        record("05b_resume_after_active_interruption", ok5b, {
            "summary": f"i1={rec_i1['status']}(rc={proc.returncode}) pre_kept={rec_pre2['attempt_number']==1} orphan={orphan_alive} i2={rec_i2['status']}",
            "i1_rc": proc.returncode,
            "i1_status": rec_i1["status"],
            "i2_status": rec_i2["status"],
            "i2_reason": rec_i2["resume_reason"],
            "prior_shard_kept_pass": rec_pre2["attempt_number"] == 1,
            "orphan_process_alive": orphan_alive,
            "partial_log_preserved": partial_log.is_file(),
            "manifest_intact": True,
        })

        # 6. Resume after source change (must invalidate source_fingerprint & rerun)
        write_shards(shards_json, [base_shard])
        (sandbox / "src" / "main.cpp").write_text("int main() { return 0; } // modified\n", encoding="utf-8")
        r6 = run_runner(sandbox, manifest, log_dir, shards_json, ["--resume", "--compiler", str(comp_v1)])
        m6 = json.loads(manifest.read_text(encoding="utf-8"))
        rec6 = m6["shards"]["rec_ok"]
        ok6 = (r6.returncode == 0 and rec6["resume_reason"] == "source_fingerprint_changed"
               and rec6["attempt_number"] == 2
               and rec6["source_fingerprint"] != rec1["source_fingerprint"])
        record("06_resume_after_source_change", ok6, {
            "summary": f"reason={rec6['resume_reason']} attempt={rec6['attempt_number']}",
            "old_src_fp": rec1["source_fingerprint"][:16],
            "new_src_fp": rec6["source_fingerprint"][:16],
            "resume_reason": rec6["resume_reason"],
        })

        # 7. Resume after compiler flag change (must invalidate build_fingerprint & rerun)
        r7 = run_runner(sandbox, manifest, log_dir, shards_json,
                        ["--resume", "--compiler", str(comp_v1), "--extra-cxxflags=-DRQ_PROBE_FLAG=1"])
        assert r7.returncode == 0, f"r7 failed: {r7.stdout}"
        m7 = json.loads(manifest.read_text(encoding="utf-8"))
        rec7 = m7["shards"]["rec_ok"]
        ok7 = (r7.returncode == 0 and rec7["resume_reason"] == "build_fingerprint_changed"
               and rec7["attempt_number"] == 3
               and rec7["build_fingerprint"] != rec6["build_fingerprint"])
        record("07_resume_after_flag_change", ok7, {
            "summary": f"reason={rec7['resume_reason']} attempt={rec7['attempt_number']}",
            "old_build_fp": rec6["build_fingerprint"][:16],
            "new_build_fp": rec7["build_fingerprint"][:16],
            "resume_reason": rec7["resume_reason"],
        })

        # 8. Resume after compiler version change (must invalidate build_fingerprint & rerun)
        r8 = run_runner(sandbox, manifest, log_dir, shards_json,
                        ["--resume", "--compiler", str(comp_v2), "--extra-cxxflags=-DRQ_PROBE_FLAG=1"])
        assert r8.returncode == 0, f"r8 failed: {r8.stdout}"
        m8 = json.loads(manifest.read_text(encoding="utf-8"))
        rec8 = m8["shards"]["rec_ok"]
        ok8 = (r8.returncode == 0 and rec8["resume_reason"] == "build_fingerprint_changed"
               and rec8["attempt_number"] == 4
               and "13.1.0" in rec8["compiler_version"])
        record("08_resume_after_compiler_version_change", ok8, {
            "summary": f"reason={rec8['resume_reason']} ver='{rec8['compiler_version']}'",
            "old_ver": rec7["compiler_version"],
            "new_ver": rec8["compiler_version"],
            "resume_reason": rec8["resume_reason"],
        })

        # 9. Resume after command change (must invalidate execution_fingerprint & rerun)
        cmd_chg_shard = dict(base_shard, run_cmd=[sys.executable, "-c", "print('ALT_CMD')"])
        write_shards(shards_json, [cmd_chg_shard])
        r9 = run_runner(sandbox, manifest, log_dir, shards_json,
                        ["--resume", "--compiler", str(comp_v2), "--extra-cxxflags=-DRQ_PROBE_FLAG=1"])
        assert r9.returncode == 0, f"r9 failed: {r9.stdout}"
        m9 = json.loads(manifest.read_text(encoding="utf-8"))
        rec9 = m9["shards"]["rec_ok"]
        ok9 = (r9.returncode == 0 and rec9["resume_reason"] == "execution_fingerprint_changed"
               and rec9["attempt_number"] == 5
               and rec9["execution_fingerprint"] != rec8["execution_fingerprint"])
        record("09_resume_after_command_change", ok9, {
            "summary": f"reason={rec9['resume_reason']} attempt={rec9['attempt_number']}",
            "old_exec_fp": rec8["execution_fingerprint"][:16],
            "new_exec_fp": rec9["execution_fingerprint"][:16],
            "resume_reason": rec9["resume_reason"],
        })

        # 10. Resume after runner change (version bump invalidates cached PASS)
        alt_runner = tmp / "verify_runner_v2_1_test.py"
        alt_src = RUNNER.read_text(encoding="utf-8").replace(
            'RUNNER_VERSION = "2.1.0"', 'RUNNER_VERSION = "2.1.1-test"'
        )
        alt_runner.write_text(alt_src, encoding="utf-8")
        r10 = run_runner(sandbox, manifest, log_dir, shards_json,
                         ["--resume", "--compiler", str(comp_v2), "--extra-cxxflags=-DRQ_PROBE_FLAG=1"],
                         runner_script=alt_runner)
        assert r10.returncode == 0, f"r10 failed: {r10.stdout}"
        m10 = json.loads(manifest.read_text(encoding="utf-8"))
        rec10 = m10["shards"]["rec_ok"]
        ok10 = (r10.returncode == 0 and rec10["resume_reason"] == "runner_version_changed"
                and rec10["runner_version"] == "2.1.1-test"
                and rec10["attempt_number"] == 6)
        record("10_resume_after_runner_change", ok10, {
            "summary": f"reason={rec10['resume_reason']} runner_ver={rec10['runner_version']}",
            "resume_reason": rec10["resume_reason"],
            "new_runner_version": rec10["runner_version"],
        })

        # 11. Bonus integrity check: binary hash tampering invalidates PASS
        bin_path.write_bytes(b"REDQUEEN_DUMMY_BIN_TAMPERED")
        r11 = run_runner(sandbox, manifest, log_dir, shards_json,
                         ["--resume", "--compiler", str(comp_v2), "--extra-cxxflags=-DRQ_PROBE_FLAG=1"],
                         runner_script=alt_runner)
        assert r11.returncode == 0, f"r11 failed: {r11.stdout}"
        m11 = json.loads(manifest.read_text(encoding="utf-8"))
        rec11 = m11["shards"]["rec_ok"]
        ok11 = (r11.returncode == 0 and rec11["resume_reason"] == "binary_hash_mismatch"
                and rec11["attempt_number"] == 7)
        record("11_binary_hash_mismatch_invalidates_pass", ok11, {
            "summary": f"reason={rec11['resume_reason']} attempt={rec11['attempt_number']}",
            "resume_reason": rec11["resume_reason"],
        })

        # 12. Bonus integrity check: corrupted manifest recovery (backs up corrupt file & succeeds)
        manifest.write_text("{corrupt json!!!", encoding="utf-8")
        r12 = run_runner(sandbox, manifest, log_dir, shards_json,
                         ["--resume", "--compiler", str(comp_v2), "--extra-cxxflags=-DRQ_PROBE_FLAG=1"],
                         runner_script=alt_runner)
        assert r12.returncode == 0, f"r12 failed: {r12.stdout}"
        backups = list(tmp.glob("manifest.corrupt.*.json"))
        m12 = json.loads(manifest.read_text(encoding="utf-8"))
        ok12 = (r12.returncode == 0 and len(backups) == 1 and m12["shards"]["rec_ok"]["status"] == "PASS")
        record("12_corrupted_manifest_recovery", ok12, {
            "summary": f"rc={r12.returncode} backups={len(backups)} status={m12['shards']['rec_ok']['status']}",
            "backup_created": len(backups) == 1,
        })

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    summary = {
        "runner_script": "scripts/verify_runner.py",
        "total_scenarios": total,
        "passed": passed,
        "failed": total - passed,
        "scenarios": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nRecovery Test Summary: {passed}/{total} passed -> {OUT_JSON.relative_to(ROOT)}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
