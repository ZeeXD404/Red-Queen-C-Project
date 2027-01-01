#!/usr/bin/env python3
"""
Red Queen C Project — Stage 6.3.2.1 Reproducible Sharded Verification Runner (v2.0.0).

Guarantees:
  - Three independent deterministic fingerprints:
      1. Source fingerprint   (C/C++/headers/tests/experiments/scripts/Makefile/configs)
      2. Build config fp      (compiler path, version, flags, ldflags, build type, arch, SIMD, sanitizer, deps, env)
      3. Execution fp         (test ID, command, seed, dataset identity, params, timeout config, runner version)
  - Safe resume: reuses previous PASS ONLY if all 3 fingerprints match + runner_version matches
                 + binary SHA-256 matches + manifest record and log file are valid.
                 FAIL, TIMEOUT, BLOCKED, SKIPPED, INTERRUPTED are NEVER treated as PASS.
  - Atomic crash-safe manifest writes (NamedTemporaryFile + fsync + os.replace + dir fsync)
    with full execution history preservation.
  - Process-group timeout termination (start_new_session + killpg) and CPU/RSS capture via wait4.
  - Isolated profiles: Release AVX2, Debug, Scalar (-mno-avx2), Combined ASan+UBSan+LSan,
                       and separate ASan-only, UBSan-only, LSan-only.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple


RUNNER_VERSION = "2.1.0"
MANIFEST_SCHEMA_VERSION = 2

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = ROOT / "logs" / "verification_manifest.json"
DEFAULT_SHARD_LOG_DIR = ROOT / "logs" / "verify_shards"

SOURCE_DIRS = ("include", "src", "tests", "experiments", "scripts", "config", "configs")
SOURCE_EXTS = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ipp",
    ".py", ".sh", ".cmake", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
}
ROOT_CONFIG_NAMES = {"Makefile", "CMakeLists.txt", ".clang-format", ".clang-tidy"}
IGNORE_DIR_PARTS = {"__pycache__", ".git", "build", "logs", "node_modules"}

RELEVANT_ENV_KEYS = (
    "ASAN_OPTIONS",
    "UBSAN_OPTIONS",
    "LSAN_OPTIONS",
    "CXXFLAGS",
    "LDFLAGS",
    "EXTRA_CXXFLAGS",
    "EXTRA_LDFLAGS",
    "ARCH_MODE",
    "OPT_LEVEL",
    "DEBUG_OPT",
    "SAN_OPT",
    "SAN_DEBUG",
)

SAN_COMBINED_ENV = {
    "ASAN_OPTIONS": "detect_leaks=1:symbolize=1",
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}
ASAN_ONLY_ENV = {
    "ASAN_OPTIONS": "detect_leaks=0:symbolize=1",
}
UBSAN_ONLY_ENV = {
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}
LSAN_ONLY_ENV = {
    "LSAN_OPTIONS": "exitcode=1:print_suppressions=0",
}

REQUIRED_SHARD_FIELDS = {
    "test_id",
    "suite",
    "command",
    "source_fingerprint",
    "build_fingerprint",
    "execution_fingerprint",
    "compiler_executable",
    "compiler_version",
    "build_type",
    "build_flags",
    "linker_flags",
    "architecture",
    "seed",
    "start_time",
    "end_time",
    "duration_sec",
    "exit_code",
    "status",
    "log_path",
    "binary_sha256",
    "attempt_number",
    "runner_version",
}

_ACTIVE_PGID: Optional[int] = None
_INTERRUPTED_SIGNAL: Optional[int] = None
_READY_FILE: Optional[Path] = None


def _emit_ready_state(state: str) -> None:
    if _READY_FILE is None:
        return
    _READY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _READY_FILE.open("a", encoding="utf-8") as rf:
        rf.write(state + "\n")
        rf.flush()
        os.fsync(rf.fileno())


def _handle_signal(signum: int, _frame: Any) -> None:
    global _INTERRUPTED_SIGNAL
    _INTERRUPTED_SIGNAL = signum
    if _ACTIVE_PGID is not None:
        try:
            os.killpg(_ACTIVE_PGID, signal.SIGTERM)
        except ProcessLookupError:
            pass
    raise KeyboardInterrupt(f"Received signal {signum}")


@dataclasses.dataclass(frozen=True)
class ShardSpec:
    name: str
    suite: str
    build_type: str  # release | debug | scalar | sanitize | asan | ubsan | lsan | custom
    simd_mode: str   # avx2 | scalar | n/a
    sanitizer_config: str
    make_build: Optional[str]
    binary: Optional[str]
    run_cmd: List[str]
    env: Dict[str, str]
    build_timeout_sec: int = 240
    run_timeout_sec: int = 120
    post_cmd: Optional[List[str]] = None
    post_timeout_sec: int = 90
    allow_known_nonblocking_fail: bool = False
    dataset_identity: str = "internal_deterministic"
    seed: str = "config_default"
    make_extra_vars: Tuple[str, ...] = ()
    custom_build_cmd: Optional[List[str]] = None
    cwd: Optional[str] = None


def build_shard_catalog() -> List[ShardSpec]:
    shards: List[ShardSpec] = []

    def add_rel(name: str, suite: str, binary: str, timeout: int = 90,
                post_cmd: Optional[List[str]] = None, nonblocking: bool = False,
                dataset: str = "internal_deterministic") -> None:
        shards.append(ShardSpec(
            name=name,
            suite=suite,
            build_type="release",
            simd_mode="avx2",
            sanitizer_config="none",
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env={},
            build_timeout_sec=240,
            run_timeout_sec=timeout,
            post_cmd=post_cmd,
            allow_known_nonblocking_fail=nonblocking,
            dataset_identity=dataset,
        ))

    def add_debug(name: str, binary: str, timeout: int = 180) -> None:
        shards.append(ShardSpec(
            name=name,
            suite="debug",
            build_type="debug",
            simd_mode="avx2",
            sanitizer_config="none",
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env={},
            build_timeout_sec=240,
            run_timeout_sec=timeout,
        ))

    def add_scalar(name: str, binary: str, timeout: int = 120) -> None:
        shards.append(ShardSpec(
            name=name,
            suite="scalar",
            build_type="scalar",
            simd_mode="scalar",
            sanitizer_config="none",
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env={},
            build_timeout_sec=240,
            run_timeout_sec=timeout,
        ))

    def add_san(name: str, suite: str, build_type: str, san_cfg: str,
                binary: str, env: Dict[str, str], timeout: int = 180) -> None:
        shards.append(ShardSpec(
            name=name,
            suite=suite,
            build_type=build_type,
            simd_mode="avx2",
            sanitizer_config=san_cfg,
            make_build=binary,
            binary=binary,
            run_cmd=[f"./{binary}"],
            env=dict(env),
            build_timeout_sec=300,
            run_timeout_sec=timeout,
        ))

    # Unit & core stage shards (Release AVX2)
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

    # Stage 6.3 / 6.3.1 / 6.3.2 / 6.4 shards
    add_rel("stage6_3_reasoning", "stage6_3", "build/bin/test_stage6_3_reasoning", timeout=90)
    add_rel("stage6_3_1_hardening", "stage6_3", "build/bin/test_stage6_3_1_hardening", timeout=120)
    add_rel("stage6_3_2_closed_loop", "stage6_3_2", "build/bin/test_stage6_3_2_closed_loop", timeout=90)
    add_rel("stage6_4_multihop_transfer", "stage6_4", "build/bin/test_stage6_4_multihop_transfer", timeout=120)
    add_rel("stage6_4_1_structural_transfer", "stage6_4", "build/bin/test_stage6_4_1_structural_transfer", timeout=120)
    add_rel("stage6_4_2_causal_validation", "stage6_4", "build/bin/test_stage6_4_2_causal_validation", timeout=120)
    add_rel("stage6_4_2_1_validity", "stage6_4", "build/bin/test_stage6_4_2_1_validity", timeout=120)
    add_rel("stage6_5_validation", "stage6_5", "build/bin/test_stage6_5_validation", timeout=120)
    add_rel("phase0_p0_closure", "phase0", "build/bin/test_phase0_p0_closure", timeout=120)
    add_rel("phase1_mkb", "phase1", "build/bin/test_phase1_mkb", timeout=120)
    add_rel("phase1_1_2_safety", "phase1", "build/bin/test_phase1_1_2_safety", timeout=120)
    add_rel("phase1_1_6_closure", "phase1", "build/bin/test_phase1_1_6_closure", timeout=120)
    add_rel("phase1_1_7_audit", "phase1", "build/bin/test_phase1_1_7_audit", timeout=180)

    # Debug (-O0 -g3) shards (isolated build/debug_avx2/bin)
    add_debug("debug_stage1_math", "build/debug_avx2/bin/test_stage1_math", timeout=90)
    add_debug("debug_stage6_3_2_closed_loop", "build/debug_avx2/bin/test_stage6_3_2_closed_loop", timeout=180)
    add_debug("debug_stage6_4_multihop_transfer", "build/debug_avx2/bin/test_stage6_4_multihop_transfer", timeout=180)
    add_debug("debug_stage6_4_1_structural_transfer", "build/debug_avx2/bin/test_stage6_4_1_structural_transfer", timeout=180)
    add_debug("debug_stage6_4_2_causal_validation", "build/debug_avx2/bin/test_stage6_4_2_causal_validation", timeout=180)
    add_debug("debug_stage6_4_2_1_validity", "build/debug_avx2/bin/test_stage6_4_2_1_validity", timeout=180)
    add_debug("debug_stage6_5_validation", "build/debug_avx2/bin/test_stage6_5_validation", timeout=180)
    add_debug("debug_phase0_p0_closure", "build/debug_avx2/bin/test_phase0_p0_closure", timeout=180)
    add_debug("debug_phase1_mkb", "build/debug_avx2/bin/test_phase1_mkb", timeout=180)
    add_debug("debug_phase1_1_2_safety", "build/debug_avx2/bin/test_phase1_1_2_safety", timeout=180)
    add_debug("debug_phase1_1_6_closure", "build/debug_avx2/bin/test_phase1_1_6_closure", timeout=180)
    add_debug("debug_phase1_1_7_audit", "build/debug_avx2/bin/test_phase1_1_7_audit", timeout=240)

    # Scalar (-mno-avx2) shards (isolated build/scalar/bin)
    for n, tname in [
        ("scalar_stage1_math", "test_stage1_math"),
        ("scalar_stage1_reliability", "test_stage1_reliability"),
        ("scalar_v2_adaptive", "test_v2_adaptive"),
        ("scalar_stage6_1_active_memory", "test_stage6_1_active_memory"),
        ("scalar_stage6_1_hardening", "test_stage6_1_hardening"),
        ("scalar_stage6_2_continual_learning", "test_stage6_2_continual_learning"),
        ("scalar_stage6_2_integrity_repair", "test_stage6_2_integrity_repair"),
        ("scalar_stage6_3_reasoning", "test_stage6_3_reasoning"),
        ("scalar_stage6_3_1_hardening", "test_stage6_3_1_hardening"),
        ("scalar_stage6_3_2_closed_loop", "test_stage6_3_2_closed_loop"),
        ("scalar_stage6_4_multihop_transfer", "test_stage6_4_multihop_transfer"),
        ("scalar_stage6_4_1_structural_transfer", "test_stage6_4_1_structural_transfer"),
        ("scalar_stage6_4_2_causal_validation", "test_stage6_4_2_causal_validation"),
        ("scalar_stage6_4_2_1_validity", "test_stage6_4_2_1_validity"),
        ("scalar_stage6_5_validation", "test_stage6_5_validation"),
        ("scalar_phase0_p0_closure", "test_phase0_p0_closure"),
        ("scalar_phase1_mkb", "test_phase1_mkb"),
        ("scalar_phase1_1_2_safety", "test_phase1_1_2_safety"),
        ("scalar_phase1_1_6_closure", "test_phase1_1_6_closure"),
        ("scalar_phase1_1_7_audit", "test_phase1_1_7_audit"),
    ]:
        add_scalar(n, f"build/scalar/bin/{tname}", timeout=120)

    san_targets = [
        ("stage1_reliability", "test_stage1_reliability", 180),
        ("v2_adaptive", "test_v2_adaptive", 180),
        ("stage6_1_active_memory", "test_stage6_1_active_memory", 180),
        ("stage6_1_hardening", "test_stage6_1_hardening", 360),
        ("stage6_2_continual_learning", "test_stage6_2_continual_learning", 180),
        ("stage6_2_integrity_repair", "test_stage6_2_integrity_repair", 180),
        ("stage6_3_reasoning", "test_stage6_3_reasoning", 180),
        ("stage6_3_1_hardening", "test_stage6_3_1_hardening", 180),
        ("stage6_3_2_closed_loop", "test_stage6_3_2_closed_loop", 180),
        ("stage6_4_multihop_transfer", "test_stage6_4_multihop_transfer", 180),
        ("stage6_4_1_structural_transfer", "test_stage6_4_1_structural_transfer", 180),
        ("stage6_4_2_causal_validation", "test_stage6_4_2_causal_validation", 180),
        ("stage6_4_2_1_validity", "test_stage6_4_2_1_validity", 180),
        ("stage6_5_validation", "test_stage6_5_validation", 180),
        ("phase0_p0_closure", "test_phase0_p0_closure", 180),
        ("phase1_mkb", "test_phase1_mkb", 180),
        ("phase1_1_2_safety", "test_phase1_1_2_safety", 180),
        ("phase1_1_6_closure", "test_phase1_1_6_closure", 180),
        ("phase1_1_7_audit", "test_phase1_1_7_audit", 240),
    ]

    # Combined ASan+UBSan+LSan
    for short, tname, to in san_targets:
        add_san(f"san_{short}", "sanitize", "sanitize", "address,undefined,leak",
                f"build/san_avx2/bin/{tname}", SAN_COMBINED_ENV, timeout=to)
    # ASan-only
    for short, tname, to in san_targets:
        add_san(f"asan_{short}", "asan", "asan", "address",
                f"build/asan_avx2/bin/{tname}", ASAN_ONLY_ENV, timeout=to)
    # UBSan-only
    for short, tname, to in san_targets:
        add_san(f"ubsan_{short}", "ubsan", "ubsan", "undefined",
                f"build/ubsan_avx2/bin/{tname}", UBSAN_ONLY_ENV, timeout=to)
    # LSan-only
    for short, tname, to in san_targets:
        add_san(f"lsan_{short}", "lsan", "lsan", "leak",
                f"build/lsan_avx2/bin/{tname}", LSAN_ONLY_ENV, timeout=to)

    # Research / Experiment shards (historical baseline failures preserved honestly)
    add_rel("exp_red_queen_lab", "experiments", "build/bin/red_queen_lab", timeout=120,
            post_cmd=["python3", "scripts/verify_lab_logs.py"])
    add_rel("exp_stage11_audit", "experiments", "build/bin/stage11_cognitive_audit", timeout=120,
            post_cmd=["python3", "scripts/verify_lab_logs.py", "--stage11"], nonblocking=True)
    add_rel("exp_reengineering_lab", "experiments", "build/bin/reengineering_lab", timeout=120,
            nonblocking=True)
    add_rel("exp_open_ended_eval", "experiments", "build/bin/open_ended_eval", timeout=120)
    add_rel("exp_open_ended_discovery", "experiments", "build/bin/open_ended_discovery_suite", timeout=150)
    add_rel("exp_invention_lab", "experiments", "build/bin/invention_and_emergence_lab", timeout=150,
            nonblocking=True)
    add_rel("exp_iter2_audit", "experiments", "build/bin/iter2_reliability_audit", timeout=150)
    add_rel("exp_gen12", "experiments", "build/bin/generalization_suite_12cat", timeout=180,
            post_cmd=["python3", "scripts/verify_lab_logs.py", "--gen12"], nonblocking=True)

    return shards


def load_custom_shards(path: Path) -> List[ShardSpec]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: List[ShardSpec] = []
    for item in raw:
        out.append(ShardSpec(
            name=item["name"],
            suite=item.get("suite", "custom"),
            build_type=item.get("build_type", "custom"),
            simd_mode=item.get("simd_mode", "n/a"),
            sanitizer_config=item.get("sanitizer_config", "none"),
            make_build=item.get("make_build"),
            binary=item.get("binary"),
            run_cmd=list(item["run_cmd"]),
            env=dict(item.get("env", {})),
            build_timeout_sec=int(item.get("build_timeout_sec", 60)),
            run_timeout_sec=int(item.get("run_timeout_sec", 60)),
            post_cmd=list(item["post_cmd"]) if item.get("post_cmd") else None,
            post_timeout_sec=int(item.get("post_timeout_sec", 30)),
            allow_known_nonblocking_fail=bool(item.get("allow_known_nonblocking_fail", False)),
            dataset_identity=item.get("dataset_identity", "custom"),
            seed=str(item.get("seed", "0")),
            custom_build_cmd=list(item["custom_build_cmd"]) if item.get("custom_build_cmd") else None,
            cwd=item.get("cwd"),
        ))
    return out


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_source_fingerprint(root: Path = ROOT) -> Tuple[str, int, List[str]]:
    """Deterministic SHA-256 over all source, header, test, experiment, script, build, and config files."""
    files: List[Path] = []
    for sub in SOURCE_DIRS:
        p = root / sub
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if not f.is_file():
                continue
            rel_parts = set(f.relative_to(root).parts)
            if rel_parts & IGNORE_DIR_PARTS:
                continue
            if f.suffix.lower() in SOURCE_EXTS or f.name in ROOT_CONFIG_NAMES:
                files.append(f)
    for name in ROOT_CONFIG_NAMES:
        f = root / name
        if f.is_file():
            files.append(f)
    files = sorted(set(files), key=lambda x: x.relative_to(root).as_posix())

    h = hashlib.sha256()
    rel_list: List[str] = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        rel_list.append(rel)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest(), len(files), rel_list


def _cmd_first_line(cmd: List[str]) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT, timeout=10)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


def resolve_compiler_info(compiler_arg: str) -> Dict[str, str]:
    resolved = shutil.which(compiler_arg) or os.path.abspath(compiler_arg)
    ver = _cmd_first_line([compiler_arg, "--version"])
    triple = _cmd_first_line([compiler_arg, "-dumpmachine"])
    return {
        "executable": resolved,
        "arg": compiler_arg,
        "version": ver,
        "target_triple": triple,
    }


def collect_dependency_versions() -> Dict[str, str]:
    return {
        "make": _cmd_first_line(["make", "--version"]),
        "ld": _cmd_first_line(["ld", "--version"]),
        "python": f"{sys.version.splitlines()[0].strip()}",
    }


def profile_flags_for_shard(sh: ShardSpec, extra_cxxflags: str, extra_ldflags: str) -> Tuple[str, str]:
    opt = os.environ.get("OPT_LEVEL", "-O2")
    debug_opt = os.environ.get("DEBUG_OPT", "-O0 -g3")
    san_opt = os.environ.get("SAN_OPT", "-O1")
    san_debug = os.environ.get("SAN_DEBUG", "-g1")
    base_ld = os.environ.get("LDFLAGS", "")
    extra_c = f" {extra_cxxflags}".rstrip()
    extra_l = f" {extra_ldflags}".rstrip()

    if sh.build_type == "release":
        arch_f = "-mno-avx2" if sh.simd_mode == "scalar" else "-mavx2"
        cxx = f"-std=c++20 {opt} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror {arch_f} -Iinclude{extra_c}"
        ld = f"{base_ld}{extra_l}".strip()
        return cxx, ld
    if sh.build_type == "debug":
        cxx = f"-std=c++20 {debug_opt} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude -DRQ_BUILD_DEBUG=1{extra_c}"
        ld = f"{base_ld}{extra_l}".strip()
        return cxx, ld
    if sh.build_type == "scalar":
        cxx = f"-std=c++20 {opt} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude{extra_c}"
        ld = f"{base_ld}{extra_l}".strip()
        return cxx, ld
    if sh.build_type == "sanitize":
        base = f"-std=c++20 {san_opt} {san_debug} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer{extra_c}"
        return f"{base} -Iinclude", f"{base} {base_ld}{extra_l}".strip()
    if sh.build_type == "asan":
        base = f"-std=c++20 {san_opt} {san_debug} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address -fno-omit-frame-pointer{extra_c}"
        return f"{base} -Iinclude", f"{base} {base_ld}{extra_l}".strip()
    if sh.build_type == "ubsan":
        base = f"-std=c++20 {san_opt} {san_debug} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=undefined -fno-omit-frame-pointer{extra_c}"
        return f"{base} -Iinclude", f"{base} {base_ld}{extra_l}".strip()
    if sh.build_type == "lsan":
        base = f"-std=c++20 {san_opt} {san_debug} -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=leak -fno-omit-frame-pointer{extra_c}"
        return f"{base} -Iinclude", f"{base} {base_ld}{extra_l}".strip()
    return f"custom{extra_c}".strip(), f"custom{extra_l}".strip()


def compute_build_fingerprint(
    sh: ShardSpec,
    compiler_info: Dict[str, str],
    build_flags: str,
    linker_flags: str,
    deps: Dict[str, str],
) -> str:
    env_snap = {k: os.environ[k] for k in RELEVANT_ENV_KEYS if k in os.environ}
    payload = {
        "compiler_executable": compiler_info["executable"],
        "compiler_version": compiler_info["version"],
        "compiler_target": compiler_info["target_triple"],
        "compiler_flags": build_flags,
        "linker_flags": linker_flags,
        "build_type": sh.build_type,
        "architecture": f"{platform.system()}-{platform.machine()}",
        "simd_mode": sh.simd_mode,
        "sanitizer_config": sh.sanitizer_config,
        "dependencies": deps,
        "env_config": env_snap,
    }
    return compute_sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def compute_execution_fingerprint(
    sh: ShardSpec,
    seed: str,
    build_timeout: int,
    run_timeout: int,
) -> str:
    payload = {
        "test_id": sh.name,
        "suite": sh.suite,
        "command": sh.run_cmd,
        "post_command": sh.post_cmd or [],
        "seed": seed,
        "dataset_identity": sh.dataset_identity,
        "parameters": {
            "make_build": sh.make_build or "",
            "custom_build_cmd": sh.custom_build_cmd or [],
            "binary": sh.binary or "",
            "env": dict(sorted(sh.env.items())),
            "nonblocking": sh.allow_known_nonblocking_fail,
        },
        "timeout_config": {
            "build_timeout_sec": build_timeout,
            "run_timeout_sec": run_timeout,
            "post_timeout_sec": sh.post_timeout_sec,
        },
        "runner_version": RUNNER_VERSION,
    }
    return compute_sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def find_readme() -> Tuple[str, str]:
    for cand in (ROOT / "README.md", ROOT.parent / "README.md"):
        if cand.is_file():
            return str(cand), compute_sha256_file(cand)
    return "", ""


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("shards"), dict):
                data.setdefault("history", [])
                return data
            raise ValueError("Manifest top-level structure invalid")
        except Exception as exc:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = manifest_path.with_suffix(f".corrupt.{ts}.json")
            try:
                shutil.copy2(manifest_path, backup)
            except Exception:
                pass
            print(f"[WARN] Corrupted manifest backed up to {backup.name}: {exc}", file=sys.stderr)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "shards": {},
        "history": [],
    }


def save_manifest_atomic(manifest_path: Path, data: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(manifest_path.parent),
        prefix=f".{manifest_path.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, manifest_path)
        dir_fd = os.open(str(manifest_path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def validate_cached_pass(
    prev: Optional[Dict[str, Any]],
    sh: ShardSpec,
    src_fp: str,
    build_fp: str,
    exec_fp: str,
    root: Path,
) -> Tuple[bool, str]:
    if not isinstance(prev, dict):
        return False, "no_prior_record"
    missing = REQUIRED_SHARD_FIELDS - set(prev.keys())
    if missing:
        return False, f"manifest_missing_fields:{','.join(sorted(missing))}"
    status = prev.get("status")
    if status != "PASS":
        return False, f"prior_status_{status}"
    if prev.get("runner_version") != RUNNER_VERSION:
        return False, "runner_version_changed"
    if prev.get("source_fingerprint") != src_fp:
        return False, "source_fingerprint_changed"
    if prev.get("build_fingerprint") != build_fp:
        return False, "build_fingerprint_changed"
    if prev.get("execution_fingerprint") != exec_fp:
        return False, "execution_fingerprint_changed"
    if sh.binary:
        bin_path = root / sh.binary
        if not bin_path.is_file():
            return False, "binary_missing"
        actual_hash = compute_sha256_file(bin_path)
        if not prev.get("binary_sha256") or actual_hash != prev.get("binary_sha256"):
            return False, "binary_hash_mismatch"
    log_rel = prev.get("log_path", "")
    log_path = Path(log_rel) if os.path.isabs(log_rel) else (root / log_rel)
    if not log_path.is_file() or log_path.stat().st_size == 0:
        return False, "log_missing_or_empty"
    try:
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False, "log_unreadable"
    if "[exit=0 " not in log_txt:
        return False, "log_missing_exit0_sentinel"
    return True, "valid_cached_pass"


def _kill_process_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_step(
    cmd: List[str],
    env_extra: Dict[str, str],
    timeout: int,
    log_handle,
    cwd: Path,
) -> Dict[str, Any]:
    global _ACTIVE_PGID
    env = os.environ.copy()
    env.update(env_extra)
    t0 = time.monotonic()
    out_chunks: List[bytes] = []
    timed_out = False
    interrupted = False
    rc = 1
    cpu_user = 0.0
    cpu_sys = 0.0
    peak_rss_kb = 0

    with tempfile.TemporaryFile() as out_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=out_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _ACTIVE_PGID = proc.pid
        _emit_ready_state(f"child_started:{proc.pid}:{proc.pid}")
        deadline = t0 + timeout
        try:
            while True:
                pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
                if pid == proc.pid:
                    cpu_user = ru.ru_utime
                    cpu_sys = ru.ru_stime
                    peak_rss_kb = int(ru.ru_maxrss)
                    if os.WIFEXITED(status):
                        rc = os.WEXITSTATUS(status)
                    elif os.WIFSIGNALED(status):
                        rc = -os.WTERMSIG(status)
                    else:
                        rc = 1
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _kill_process_group(proc.pid)
                    try:
                        _, _, ru = os.wait4(proc.pid, 0)
                        cpu_user = ru.ru_utime
                        cpu_sys = ru.ru_stime
                        peak_rss_kb = int(ru.ru_maxrss)
                    except ChildProcessError:
                        pass
                    rc = 124
                    break
                time.sleep(0.03)
        except KeyboardInterrupt:
            interrupted = True
            _kill_process_group(proc.pid)
            try:
                _, _, ru = os.wait4(proc.pid, 0)
                cpu_user = ru.ru_utime
                cpu_sys = ru.ru_stime
                peak_rss_kb = int(ru.ru_maxrss)
            except ChildProcessError:
                pass
            rc = 128 + (_INTERRUPTED_SIGNAL or signal.SIGINT)
        finally:
            _ACTIVE_PGID = None

        out_f.seek(0)
        out_chunks.append(out_f.read())

    dt = time.monotonic() - t0
    out_txt = b"".join(out_chunks).decode("utf-8", errors="replace")
    log_handle.write(f"$ {' '.join(cmd)}\n")
    log_handle.write(out_txt)
    if timed_out:
        log_handle.write(f"\n[TIMEOUT after {timeout}s elapsed={dt:.3f}s cpu={cpu_user+cpu_sys:.3f}s rss_kb={peak_rss_kb}]\n\n")
    elif interrupted:
        log_handle.write(f"\n[INTERRUPTED rc={rc} elapsed={dt:.3f}s cpu={cpu_user+cpu_sys:.3f}s rss_kb={peak_rss_kb}]\n\n")
    else:
        log_handle.write(f"\n[exit={rc} elapsed={dt:.3f}s cpu={cpu_user+cpu_sys:.3f}s rss_kb={peak_rss_kb}]\n\n")
    log_handle.flush()

    return {
        "rc": rc,
        "elapsed": dt,
        "timed_out": timed_out,
        "interrupted": interrupted,
        "cpu_user_sec": cpu_user,
        "cpu_sys_sec": cpu_sys,
        "peak_rss_kb": peak_rss_kb,
    }


def select_shards(catalog: List[ShardSpec], suite: str, explicit: Optional[str]) -> List[ShardSpec]:
    if explicit:
        wanted = {x.strip() for x in explicit.split(",") if x.strip()}
        return [s for s in catalog if s.name in wanted]
    if suite == "custom":
        return list(catalog)
    if suite == "unit":
        return [s for s in catalog if s.suite == "unit"]
    if suite == "stage6":
        return [s for s in catalog if s.suite == "stage6"]
    if suite == "stage6_3":
        return [s for s in catalog if s.suite in ("stage6_3", "stage6_3_2")]
    if suite == "stage6_3_2":
        return [s for s in catalog if s.suite == "stage6_3_2"]
    if suite == "stage6_4":
        return [s for s in catalog if s.suite == "stage6_4"]
    if suite == "regression":
        return [s for s in catalog if s.suite in ("unit", "stage6", "stage6_3", "stage6_3_2", "stage6_4", "stage6_5", "phase0", "phase1")]
    if suite == "debug":
        return [s for s in catalog if s.suite == "debug"]
    if suite == "scalar":
        return [s for s in catalog if s.suite == "scalar"]
    if suite == "sanitize":
        return [s for s in catalog if s.suite == "sanitize"]
    if suite == "asan":
        return [s for s in catalog if s.suite == "asan"]
    if suite == "ubsan":
        return [s for s in catalog if s.suite == "ubsan"]
    if suite == "lsan":
        return [s for s in catalog if s.suite == "lsan"]
    if suite == "experiments":
        return [s for s in catalog if s.suite == "experiments"]
    if suite == "all":
        return [s for s in catalog if s.suite in ("unit", "stage6", "stage6_3", "stage6_3_2", "stage6_4", "stage6_5", "phase0", "phase1", "scalar", "sanitize")]
    if suite == "full_with_experiments":
        return [s for s in catalog if s.suite != "asan" and s.suite != "ubsan" and s.suite != "lsan" and s.suite != "debug"]
    raise ValueError(f"Unknown suite: {suite}")


def main() -> int:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    parser = argparse.ArgumentParser(description="Red Queen modular verification runner v2.0.0")
    parser.add_argument(
        "--suite",
        default="regression",
        choices=[
            "unit", "stage6", "stage6_3", "stage6_3_2", "stage6_4", "regression",
            "debug", "scalar", "sanitize", "asan", "ubsan", "lsan",
            "experiments", "all", "full_with_experiments", "custom",
        ],
    )
    parser.add_argument("--shards", default=None, help="Comma-separated shard names")
    parser.add_argument("--resume", action="store_true", help="Reuse valid cached PASS matching all fingerprints and binary hash")
    parser.add_argument("--rel-jobs", type=int, default=3)
    parser.add_argument("--san-jobs", type=int, default=2)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--extra-cxxflags", default="")
    parser.add_argument("--extra-ldflags", default="")
    parser.add_argument("--override-build-timeout", type=int, default=None)
    parser.add_argument("--override-run-timeout", type=int, default=None)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--log-dir", default=str(DEFAULT_SHARD_LOG_DIR))
    parser.add_argument("--source-root", default=str(ROOT))
    parser.add_argument("--custom-shards-json", default=None)
    parser.add_argument("--ready-file", default=None, help="Optional readiness handshake state file")
    args = parser.parse_args()

    global _READY_FILE
    _READY_FILE = Path(args.ready_file).resolve() if args.ready_file else None
    if _READY_FILE is not None:
        _READY_FILE.parent.mkdir(parents=True, exist_ok=True)
        _READY_FILE.write_text("", encoding="utf-8")
    _emit_ready_state("handlers_installed")

    work_root = Path(args.source_root).resolve()
    manifest_path = Path(args.manifest).resolve()
    log_dir = Path(args.log_dir).resolve()

    if args.custom_shards_json:
        catalog = load_custom_shards(Path(args.custom_shards_json).resolve())
        selected = select_shards(catalog, "custom", args.shards)
    else:
        catalog = build_shard_catalog()
        selected = select_shards(catalog, args.suite, args.shards)

    if not selected:
        print("No matching shards selected.", file=sys.stderr)
        return 2

    src_fp, src_count, _ = compute_source_fingerprint(work_root)
    readme_path, readme_sha = find_readme()
    compiler_info = resolve_compiler_info(args.compiler)
    deps_info = collect_dependency_versions()
    arch_str = f"{platform.system()}-{platform.machine()}"

    manifest = load_manifest(manifest_path)
    manifest["schema_version"] = MANIFEST_SCHEMA_VERSION
    manifest["runner_version"] = RUNNER_VERSION
    manifest["source_fingerprint"] = src_fp
    manifest["source_fingerprint_short"] = src_fp[:16]
    manifest["source_files"] = src_count
    manifest["readme_path"] = readme_path
    manifest["readme_sha256"] = readme_sha
    manifest["compiler"] = compiler_info["version"]
    manifest["compiler_executable"] = compiler_info["executable"]
    manifest["architecture"] = arch_str
    manifest["dependencies"] = deps_info
    manifest["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    shards_map: Dict[str, Dict[str, Any]] = manifest.setdefault("shards", {})
    history: List[Dict[str, Any]] = manifest.setdefault("history", [])

    log_dir.mkdir(parents=True, exist_ok=True)
    save_manifest_atomic(manifest_path, manifest)
    _emit_ready_state("manifest_initialized")

    failures = 0
    skipped = 0
    interrupted_global = False

    print(f"=== Red Queen Verification Runner v{RUNNER_VERSION} "
          f"(suite={args.suite}, shards={len(selected)}, fp={src_fp[:16]}, files={src_count}) ===")

    try:
        for idx, sh in enumerate(selected, 1):
            b_flags, l_flags = profile_flags_for_shard(sh, args.extra_cxxflags, args.extra_ldflags)
            eff_b_timeout = args.override_build_timeout if args.override_build_timeout is not None else sh.build_timeout_sec
            eff_r_timeout = args.override_run_timeout if args.override_run_timeout is not None else sh.run_timeout_sec
            eff_seed = args.seed if args.seed is not None else sh.seed

            build_fp = compute_build_fingerprint(sh, compiler_info, b_flags, l_flags, deps_info)
            exec_fp = compute_execution_fingerprint(sh, eff_seed, eff_b_timeout, eff_r_timeout)

            prev = shards_map.get(sh.name)
            resume_ok, resume_reason = (False, "resume_disabled")
            if args.resume:
                resume_ok, resume_reason = validate_cached_pass(prev, sh, src_fp, build_fp, exec_fp, work_root)
                if resume_ok:
                    skipped += 1
                    print(f"[{idx}/{len(selected)}] SKIP (valid PASS cached) {sh.name}")
                    continue

            _emit_ready_state(f"entering_shard:{sh.name}")
            attempt_num = 1
            if isinstance(prev, dict) and isinstance(prev.get("attempt_number"), int):
                attempt_num = prev["attempt_number"] + 1

            jobs = args.san_jobs if sh.suite in ("sanitize", "asan", "ubsan", "lsan") else args.rel_jobs
            log_path = log_dir / f"{sh.name}.attempt{attempt_num}.log"
            shard_cwd = Path(sh.cwd).resolve() if sh.cwd else work_root
            start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            t_total0 = time.monotonic()

            b_res: Dict[str, Any] = {"rc": 0, "elapsed": 0.0, "timed_out": False, "interrupted": False,
                                     "cpu_user_sec": 0.0, "cpu_sys_sec": 0.0, "peak_rss_kb": 0}
            r_res = dict(b_res)
            p_res = dict(b_res)

            early_interrupt = False
            try:
                with log_path.open("w", encoding="utf-8") as lf:
                    lf.write(f"# shard={sh.name} attempt={attempt_num} runner=v{RUNNER_VERSION}\n")
                    lf.write(f"# src_fp={src_fp}\n# build_fp={build_fp}\n# exec_fp={exec_fp}\n")
                    lf.write(f"# resume_reason={resume_reason}\n\n")

                    if sh.custom_build_cmd:
                        b_res = run_step(sh.custom_build_cmd, sh.env, eff_b_timeout, lf, shard_cwd)
                    elif sh.make_build:
                        mk_cmd = [
                            "make",
                            f"-j{jobs}",
                            f"CXX={args.compiler}",
                            f"REL_JOBS={args.rel_jobs}",
                            f"SAN_JOBS={args.san_jobs}",
                        ]
                        if args.extra_cxxflags:
                            mk_cmd.append(f"EXTRA_CXXFLAGS={args.extra_cxxflags}")
                        if args.extra_ldflags:
                            mk_cmd.append(f"EXTRA_LDFLAGS={args.extra_ldflags}")
                        mk_cmd.extend(sh.make_extra_vars)
                        mk_cmd.append(sh.make_build)
                        b_res = run_step(mk_cmd, sh.env, eff_b_timeout, lf, shard_cwd)

                    if b_res["rc"] == 0 and not b_res["timed_out"] and not b_res["interrupted"]:
                        r_res = run_step(sh.run_cmd, sh.env, eff_r_timeout, lf, shard_cwd)
                        if r_res["rc"] == 0 and not r_res["timed_out"] and not r_res["interrupted"] and sh.post_cmd:
                            p_res = run_step(sh.post_cmd, sh.env, sh.post_timeout_sec, lf, shard_cwd)
            except KeyboardInterrupt:
                early_interrupt = True
                if not log_path.exists():
                    log_path.write_text(
                        f"# shard={sh.name} attempt={attempt_num} interrupted_before_step\n",
                        encoding="utf-8",
                    )

            end_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            total_dt = time.monotonic() - t_total0
            timed_out = bool(b_res["timed_out"] or r_res["timed_out"] or p_res["timed_out"])
            interrupted = bool(early_interrupt or b_res["interrupted"] or r_res["interrupted"] or p_res["interrupted"])

            if early_interrupt:
                rc = 128 + (_INTERRUPTED_SIGNAL or signal.SIGINT)
            elif b_res["rc"] != 0 or b_res["timed_out"] or b_res["interrupted"]:
                rc = b_res["rc"]
            elif r_res["rc"] != 0 or r_res["timed_out"] or r_res["interrupted"]:
                rc = r_res["rc"]
            else:
                rc = p_res["rc"]

            if interrupted:
                status = "INTERRUPTED"
                interrupted_global = True
            elif timed_out:
                status = "TIMEOUT"
            elif rc == 0:
                status = "PASS"
            else:
                status = "FAIL"

            bin_sha = compute_sha256_file(work_root / sh.binary) if sh.binary else ""
            try:
                log_rel = log_path.relative_to(work_root).as_posix()
            except ValueError:
                log_rel = str(log_path)

            record: Dict[str, Any] = {
                "test_id": sh.name,
                "suite": sh.suite,
                "command": sh.run_cmd,
                "post_command": sh.post_cmd or [],
                "binary": sh.binary or "",
                "binary_sha256": bin_sha,
                "source_fingerprint": src_fp,
                "build_fingerprint": build_fp,
                "execution_fingerprint": exec_fp,
                "compiler_executable": compiler_info["executable"],
                "compiler_version": compiler_info["version"],
                "build_type": sh.build_type,
                "build_flags": b_flags,
                "linker_flags": l_flags,
                "architecture": arch_str,
                "simd_mode": sh.simd_mode,
                "sanitizer_config": sh.sanitizer_config,
                "seed": eff_seed,
                "dataset_identity": sh.dataset_identity,
                "start_time": start_iso,
                "end_time": end_iso,
                "duration_sec": round(total_dt, 4),
                "build_sec": round(b_res["elapsed"], 4),
                "run_sec": round(r_res["elapsed"] + p_res["elapsed"], 4),
                "cpu_user_sec": round(b_res["cpu_user_sec"] + r_res["cpu_user_sec"] + p_res["cpu_user_sec"], 4),
                "cpu_sys_sec": round(b_res["cpu_sys_sec"] + r_res["cpu_sys_sec"] + p_res["cpu_sys_sec"], 4),
                "peak_rss_kb": max(b_res["peak_rss_kb"], r_res["peak_rss_kb"], p_res["peak_rss_kb"]),
                "exit_code": rc,
                "status": status,
                "timed_out": timed_out,
                "log_path": log_rel,
                "attempt_number": attempt_num,
                "runner_version": RUNNER_VERSION,
                "nonblocking": sh.allow_known_nonblocking_fail,
                "resume_reason": resume_reason,
            }

            shards_map[sh.name] = record
            history.append(record)
            manifest["updated_at"] = end_iso
            save_manifest_atomic(manifest_path, manifest)
            _emit_ready_state(f"shard_recorded:{sh.name}:{status}")

            tag = status if not (status != "PASS" and sh.allow_known_nonblocking_fail) else f"{status} (recorded-baseline)"
            print(f"[{idx}/{len(selected)}] {tag:22s} {sh.name:36s} "
                  f"build={b_res['elapsed']:5.1f}s run={r_res['elapsed']+p_res['elapsed']:5.1f}s "
                  f"rss={record['peak_rss_kb']}KB ({resume_reason})")
            if status != "PASS" and not sh.allow_known_nonblocking_fail:
                failures += 1
            if interrupted_global:
                break
    except KeyboardInterrupt:
        interrupted_global = True
        manifest["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save_manifest_atomic(manifest_path, manifest)

    print(f"Manifest saved atomically: {manifest_path} (skipped={skipped}, failures={failures}, interrupted={interrupted_global})")
    if interrupted_global:
        return 128 + (_INTERRUPTED_SIGNAL or signal.SIGINT)
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
