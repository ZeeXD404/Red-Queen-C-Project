#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs
MANIFEST="logs/audit_manifest.json"
COMPILER_VER="$(g++ --version | head -n 1 | sed 's/"/\\"/g')"
START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

TARGETS=(
  "stage1:make stage1"
  "stage2:make stage2"
  "stage3:make stage3"
  "stage4:make stage4"
  "stage5:make stage5"
  "stage6:make stage6"
  "stage7:make stage7"
  "stage8:make stage8"
  "v2_tests:make v2_tests"
  "sanitize:make sanitize"
  "scalar_mno_avx2:g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude tests/test_stage1_math.cpp src/math/linalg.cpp -o /tmp/test_stage1_scalar && /tmp/test_stage1_scalar && rm -f /tmp/test_stage1_scalar"
  "stage11:make stage11"
  "invention_lab:make invention_lab"
  "reengineering_lab_full:make reengineering_lab_full"
  "open_ended_eval:make open_ended_eval"
  "discovery_suite:make discovery_suite"
)

echo "{" > "${MANIFEST}"
echo "  \"timestamp_start_utc\": \"${START_UTC}\"," >> "${MANIFEST}"
echo "  \"compiler\": \"${COMPILER_VER}\"," >> "${MANIFEST}"
echo "  \"cxxflags\": \"-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude\"," >> "${MANIFEST}"
echo "  \"results\": [" >> "${MANIFEST}"

TOTAL=${#TARGETS[@]}
IDX=0
ANY_FAIL=0

for ENTRY in "${TARGETS[@]}"; do
  NAME="${ENTRY%%:*}"
  CMD="${ENTRY#*:}"
  IDX=$((IDX + 1))
  T0=$(date +%s%3N)
  echo ">>> Running ${NAME}: ${CMD}"
  eval "${CMD}" > "logs/audit_${NAME}.log" 2>&1
  RC=$?
  T1=$(date +%s%3N)
  ELAPSED=$((T1 - T0))
  STATUS="PASS"
  if [ ${RC} -ne 0 ]; then
    STATUS="FAIL"
    ANY_FAIL=1
  fi
  echo "    [${STATUS}] ${NAME} (exit=${RC}, ${ELAPSED} ms)"
  COMMA=","
  if [ ${IDX} -eq ${TOTAL} ]; then COMMA=""; fi
  echo "    {\"target\": \"${NAME}\", \"command\": \"${CMD}\", \"status\": \"${STATUS}\", \"exit_code\": ${RC}, \"elapsed_ms\": ${ELAPSED}}${COMMA}" >> "${MANIFEST}"
done

END_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  ]," >> "${MANIFEST}"
echo "  \"timestamp_end_utc\": \"${END_UTC}\"," >> "${MANIFEST}"
echo "  \"overall_exit_code\": ${ANY_FAIL}" >> "${MANIFEST}"
echo "}" >> "${MANIFEST}"

exit ${ANY_FAIL}
