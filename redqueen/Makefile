CXX := g++
CXX_VERSION := $(shell $(CXX) --version 2>/dev/null | head -n 1)
ARCH_MODE ?= avx2
ifeq ($(ARCH_MODE),scalar)
ARCH_FLAGS := -mno-avx2
else
ARCH_FLAGS := -mavx2
endif

REL_JOBS ?= 3
SAN_JOBS ?= 2
OPT_LEVEL ?= -O2
DEBUG_OPT ?= -O0 -g3
SAN_OPT ?= -O1
SAN_DEBUG ?= -g1
EXTRA_CXXFLAGS ?=
EXTRA_LDFLAGS ?=
LDFLAGS ?=

BUILD_DIR := build
BIN_DIR := $(BUILD_DIR)/bin

# Isolated build directories per configuration (zero object or binary collisions)
ifeq ($(ARCH_MODE),scalar)
REL_OBJ_DIR := $(BUILD_DIR)/rel_scalar/obj
REL_BIN_DIR := $(BUILD_DIR)/rel_scalar/bin
else
REL_OBJ_DIR := $(BUILD_DIR)/rel_$(ARCH_MODE)/obj
REL_BIN_DIR := $(BIN_DIR)
endif

DEBUG_OBJ_DIR := $(BUILD_DIR)/debug_$(ARCH_MODE)/obj
DEBUG_BIN_DIR := $(BUILD_DIR)/debug_$(ARCH_MODE)/bin

SCALAR_OBJ_DIR := $(BUILD_DIR)/scalar/obj
SCALAR_BIN_DIR := $(BUILD_DIR)/scalar/bin

SAN_DIR_TAG := san_$(ARCH_MODE)$(if $(filter -O0,$(SAN_OPT)),_o0,)
SAN_OBJ_DIR := $(BUILD_DIR)/$(SAN_DIR_TAG)/obj
SAN_BIN_DIR := $(BUILD_DIR)/$(SAN_DIR_TAG)/bin
SAN_BIN_SUFFIX := $(if $(filter -O0,$(SAN_OPT)),_o0_san,_san)

ASAN_OBJ_DIR := $(BUILD_DIR)/asan_$(ARCH_MODE)/obj
ASAN_BIN_DIR := $(BUILD_DIR)/asan_$(ARCH_MODE)/bin

UBSAN_OBJ_DIR := $(BUILD_DIR)/ubsan_$(ARCH_MODE)/obj
UBSAN_BIN_DIR := $(BUILD_DIR)/ubsan_$(ARCH_MODE)/bin

LSAN_OBJ_DIR := $(BUILD_DIR)/lsan_$(ARCH_MODE)/obj
LSAN_BIN_DIR := $(BUILD_DIR)/lsan_$(ARCH_MODE)/bin

# Base compiler & linker flags per isolated configuration
BASE_CXXFLAGS := -std=c++20 $(OPT_LEVEL) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -Iinclude $(EXTRA_CXXFLAGS)
REL_LDFLAGS := $(LDFLAGS) $(EXTRA_LDFLAGS)
CXXFLAGS := $(BASE_CXXFLAGS) -MMD -MP -DRQ_COMPILER_FLAGS='"$(BASE_CXXFLAGS)"'

DEBUG_BASE_CXXFLAGS := -std=c++20 $(DEBUG_OPT) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -Iinclude -DRQ_BUILD_DEBUG=1 $(EXTRA_CXXFLAGS)
DEBUG_LDFLAGS := $(LDFLAGS) $(EXTRA_LDFLAGS)
DEBUG_CXXFLAGS := $(DEBUG_BASE_CXXFLAGS) -MMD -MP -DRQ_COMPILER_FLAGS='"$(DEBUG_BASE_CXXFLAGS)"'

SCALAR_BASE_CXXFLAGS := -std=c++20 $(OPT_LEVEL) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude $(EXTRA_CXXFLAGS)
SCALAR_LDFLAGS := $(LDFLAGS) $(EXTRA_LDFLAGS)
SCALAR_CXXFLAGS := $(SCALAR_BASE_CXXFLAGS) -MMD -MP -DRQ_COMPILER_FLAGS='"$(SCALAR_BASE_CXXFLAGS)"'

SAN_BASE_FLAGS := -std=c++20 $(SAN_OPT) $(SAN_DEBUG) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer $(EXTRA_CXXFLAGS)
SAN_CXXFLAGS := $(SAN_BASE_FLAGS) -Iinclude -MMD -MP
SAN_LDFLAGS := $(SAN_BASE_FLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS)

ASAN_BASE_FLAGS := -std=c++20 $(SAN_OPT) $(SAN_DEBUG) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -fsanitize=address -fno-omit-frame-pointer $(EXTRA_CXXFLAGS)
ASAN_CXXFLAGS := $(ASAN_BASE_FLAGS) -Iinclude -MMD -MP
ASAN_LDFLAGS := $(ASAN_BASE_FLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS)

UBSAN_BASE_FLAGS := -std=c++20 $(SAN_OPT) $(SAN_DEBUG) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -fsanitize=undefined -fno-omit-frame-pointer $(EXTRA_CXXFLAGS)
UBSAN_CXXFLAGS := $(UBSAN_BASE_FLAGS) -Iinclude -MMD -MP
UBSAN_LDFLAGS := $(UBSAN_BASE_FLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS)

LSAN_BASE_FLAGS := -std=c++20 $(SAN_OPT) $(SAN_DEBUG) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -fsanitize=leak -fno-omit-frame-pointer $(EXTRA_CXXFLAGS)
LSAN_CXXFLAGS := $(LSAN_BASE_FLAGS) -Iinclude -MMD -MP
LSAN_LDFLAGS := $(LSAN_BASE_FLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS)

# Stamp contents encode compiler path, compiler version, CXXFLAGS, and LDFLAGS.
REL_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(BASE_CXXFLAGS)|$(REL_LDFLAGS)
DEBUG_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(DEBUG_BASE_CXXFLAGS)|$(DEBUG_LDFLAGS)
SCALAR_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(SCALAR_BASE_CXXFLAGS)|$(SCALAR_LDFLAGS)
SAN_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(SAN_BASE_FLAGS)|$(SAN_LDFLAGS)
ASAN_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(ASAN_BASE_FLAGS)|$(ASAN_LDFLAGS)
UBSAN_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(UBSAN_BASE_FLAGS)|$(UBSAN_LDFLAGS)
LSAN_STAMP_VAL := $(CXX)|$(CXX_VERSION)|$(LSAN_BASE_FLAGS)|$(LSAN_LDFLAGS)

# Longest-processing-time-first ordering minimizes tail latency during parallel builds.
CORE_SRCS := \
	src/engine/red_queen_agent.cpp \
	src/reasoning/math_processor.cpp \
	src/simulation/world_model.cpp \
	src/simulation/novel_env_generator.cpp \
	src/diag/diagnostics.cpp \
	src/reasoning/mechanism_synthesizer.cpp \
	src/control/cognitive_controller.cpp \
	src/diag/replay.cpp \
	src/memory/associative_memory.cpp \
	src/reasoning/vsa_reasoning.cpp \
	src/reasoning/hypothesis_engine.cpp \
	src/reasoning/multi_hop_reasoner.cpp \
	src/reasoning/structural_transfer.cpp \
	src/engine/procedural_gating.cpp \
	src/diag/state_inspector.cpp \
	src/neural/cfc_cell.cpp \
	src/neural/predictive_coding.cpp \
	src/neural/eprop_rnn.cpp \
	src/memory/working_memory.cpp \
	src/learning/continual_learning.cpp \
	src/mkb/mkb_bitstream.cpp \
	src/mkb/mkb_char_codec.cpp \
	src/mkb/mkb_number.cpp \
	src/mkb/mkb_concept_store.cpp \
	src/mkb/mkb_decoders.cpp \
	src/mkb/mkb_bridge.cpp \
	src/mkb/mkb_cognitive_engine.cpp \
	src/mkb/mkb_rule_discovery.cpp \
	src/mkb/mkb_efficiency.cpp \
	src/math/linalg.cpp

STAGE1_CORE_SRCS := src/math/linalg.cpp

SAN_TEST_SRCS := \
	tests/test_phase1_1_7_audit.cpp \
	tests/test_phase1_1_6_closure.cpp \
	tests/test_phase1_1_2_safety.cpp \
	tests/test_phase1_mkb.cpp \
	tests/test_phase0_p0_closure.cpp \
	tests/test_stage6_5_validation.cpp \
	tests/test_stage6_4_2_causal_validation.cpp \
	tests/test_stage6_4_2_1_validity.cpp \
	tests/test_stage6_4_1_structural_transfer.cpp \
	tests/test_stage6_4_multihop_transfer.cpp \
	tests/test_stage6_3_2_closed_loop.cpp \
	tests/test_stage6_3_1_hardening.cpp \
	tests/test_stage6_3_reasoning.cpp \
	tests/test_stage6_2_integrity_repair.cpp \
	tests/test_stage6_2_continual_learning.cpp \
	tests/test_stage6_1_hardening.cpp \
	tests/test_stage6_1_active_memory.cpp \
	tests/test_v2_adaptive.cpp \
	tests/test_stage1_reliability.cpp

SCALAR_TEST_NAMES := \
	test_stage1_math \
	test_stage1_reliability \
	test_v2_adaptive \
	test_stage6_1_active_memory \
	test_stage6_1_hardening \
	test_stage6_2_continual_learning \
	test_stage6_2_integrity_repair \
	test_stage6_3_reasoning \
	test_stage6_3_1_hardening \
	test_stage6_3_2_closed_loop \
	test_stage6_4_multihop_transfer \
	test_stage6_4_1_structural_transfer \
	test_stage6_4_2_causal_validation \
	test_stage6_4_2_1_validity \
	test_stage6_5_validation \
	test_phase0_p0_closure \
	test_phase1_mkb \
	test_phase1_1_2_safety \
	test_phase1_1_6_closure \
	test_phase1_1_7_audit

REL_TEST_NAMES := \
	test_stage1_math \
	test_stage1_reliability \
	test_stage2_contracts \
	test_stage3_neural \
	exp_stage3_lab \
	test_stage4_memory \
	test_stage5_reasoning \
	test_stage6_simulation \
	test_stage8_integration \
	test_v2_adaptive \
	test_diagnostics \
	test_stage2_3_regressions \
	test_stage6_1_active_memory \
	test_stage6_1_hardening \
	test_stage6_2_continual_learning \
	test_stage6_2_integrity_repair \
	test_stage6_3_reasoning \
	test_stage6_3_1_hardening \
	test_stage6_3_2_closed_loop \
	test_stage6_4_multihop_transfer \
	test_stage6_4_1_structural_transfer \
	test_stage6_4_2_causal_validation \
	test_stage6_4_2_1_validity \
	test_stage6_5_validation \
	test_phase0_p0_closure \
	test_phase1_mkb \
	test_phase1_1_2_safety \
	test_phase1_1_6_closure \
	test_phase1_1_7_audit

EXP_NAMES := \
	red_queen_lab \
	stage11_cognitive_audit \
	reengineering_lab \
	open_ended_eval \
	open_ended_discovery_suite \
	invention_and_emergence_lab \
	iter2_reliability_audit \
	generalization_suite_12cat \
	stage6_3_2_causal_ablation \
	stage6_3_2_trace_resource_audit \
	stage6_4_benchmark_suite \
	stage6_4_1_emergence_lab \
	stage6_4_2_emergence_causal_lab \
	stage6_4_2_1_emergence_validity_lab \
	stage6_5_cognitive_validation_lab \
	phase0_validation_lab \
	phase1_mkb_validation_lab \
	phase1_1_1_causal_lab \
	phase1_1_3_integration_lab \
	phase1_1_4_discovery_lab \
	phase1_1_5_backend_parity_lab \
	phase1_1_6_scientific_closure_lab

# Object lists
STAGE1_CORE_OBJS := $(patsubst src/%.cpp,$(REL_OBJ_DIR)/%.o,$(STAGE1_CORE_SRCS))
CORE_OBJS := $(patsubst src/%.cpp,$(REL_OBJ_DIR)/%.o,$(CORE_SRCS))
REL_TEST_OBJS := $(patsubst %,$(REL_OBJ_DIR)/tests/%.o,$(filter test_%,$(REL_TEST_NAMES)))
REL_EXP_OBJS := $(REL_OBJ_DIR)/experiments/exp_stage3_lab.o $(patsubst %,$(REL_OBJ_DIR)/experiments/%.o,$(EXP_NAMES))

DEBUG_STAGE1_OBJS := $(patsubst src/%.cpp,$(DEBUG_OBJ_DIR)/%.o,$(STAGE1_CORE_SRCS))
DEBUG_CORE_OBJS := $(patsubst src/%.cpp,$(DEBUG_OBJ_DIR)/%.o,$(CORE_SRCS))

SCALAR_STAGE1_OBJS := $(patsubst src/%.cpp,$(SCALAR_OBJ_DIR)/%.o,$(STAGE1_CORE_SRCS))
SCALAR_CORE_OBJS := $(patsubst src/%.cpp,$(SCALAR_OBJ_DIR)/%.o,$(CORE_SRCS))
SCALAR_TEST_OBJS := $(patsubst %,$(SCALAR_OBJ_DIR)/tests/%.o,$(SCALAR_TEST_NAMES))

SAN_OBJS := $(patsubst src/%.cpp,$(SAN_OBJ_DIR)/%.o,$(CORE_SRCS))
SAN_TEST_OBJS := $(patsubst tests/%.cpp,$(SAN_OBJ_DIR)/tests/%.o,$(SAN_TEST_SRCS))

ASAN_OBJS := $(patsubst src/%.cpp,$(ASAN_OBJ_DIR)/%.o,$(CORE_SRCS))
ASAN_TEST_OBJS := $(patsubst tests/%.cpp,$(ASAN_OBJ_DIR)/tests/%.o,$(SAN_TEST_SRCS))

UBSAN_OBJS := $(patsubst src/%.cpp,$(UBSAN_OBJ_DIR)/%.o,$(CORE_SRCS))
UBSAN_TEST_OBJS := $(patsubst tests/%.cpp,$(UBSAN_OBJ_DIR)/tests/%.o,$(SAN_TEST_SRCS))

LSAN_OBJS := $(patsubst src/%.cpp,$(LSAN_OBJ_DIR)/%.o,$(CORE_SRCS))
LSAN_TEST_OBJS := $(patsubst tests/%.cpp,$(LSAN_OBJ_DIR)/tests/%.o,$(SAN_TEST_SRCS))

# Dependency files (tracks header changes in both core AND test/experiment TUs)
ALL_DEPS := \
	$(CORE_OBJS:.o=.d) $(REL_TEST_OBJS:.o=.d) $(REL_EXP_OBJS:.o=.d) \
	$(DEBUG_CORE_OBJS:.o=.d) $(DEBUG_OBJ_DIR)/tests/test_stage6_3_2_closed_loop.d $(DEBUG_OBJ_DIR)/tests/test_stage6_4_multihop_transfer.d $(DEBUG_OBJ_DIR)/tests/test_stage6_4_1_structural_transfer.d $(DEBUG_OBJ_DIR)/tests/test_stage6_4_2_causal_validation.d $(DEBUG_OBJ_DIR)/tests/test_stage6_4_2_1_validity.d $(DEBUG_OBJ_DIR)/tests/test_stage6_5_validation.d $(DEBUG_OBJ_DIR)/tests/test_phase0_p0_closure.d $(DEBUG_OBJ_DIR)/tests/test_phase1_mkb.d $(DEBUG_OBJ_DIR)/tests/test_phase1_1_2_safety.d $(DEBUG_OBJ_DIR)/tests/test_phase1_1_6_closure.d $(DEBUG_OBJ_DIR)/tests/test_phase1_1_7_audit.d \
	$(SCALAR_CORE_OBJS:.o=.d) $(SCALAR_TEST_OBJS:.o=.d) \
	$(SAN_OBJS:.o=.d) $(SAN_TEST_OBJS:.o=.d) \
	$(ASAN_OBJS:.o=.d) $(ASAN_TEST_OBJS:.o=.d) \
	$(UBSAN_OBJS:.o=.d) $(UBSAN_TEST_OBJS:.o=.d) \
	$(LSAN_OBJS:.o=.d) $(LSAN_TEST_OBJS:.o=.d)

# Flags stamp files
REL_FLAGS_STAMP := $(REL_OBJ_DIR)/.flags
DEBUG_FLAGS_STAMP := $(DEBUG_OBJ_DIR)/.flags
SCALAR_FLAGS_STAMP := $(SCALAR_OBJ_DIR)/.flags
SAN_FLAGS_STAMP := $(SAN_OBJ_DIR)/.flags
ASAN_FLAGS_STAMP := $(ASAN_OBJ_DIR)/.flags
UBSAN_FLAGS_STAMP := $(UBSAN_OBJ_DIR)/.flags
LSAN_FLAGS_STAMP := $(LSAN_OBJ_DIR)/.flags

# Sanitizer runtime environments
SAN_ENV := ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
ASAN_ENV := ASAN_OPTIONS=detect_leaks=0:symbolize=1
UBSAN_ENV := UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
LSAN_ENV := LSAN_OPTIONS=exitcode=1:print_suppressions=0

.PHONY: all stage1 stage1_reliability stage2 stage3 stage4 stage5 stage6 stage7 stage8 stage11 \
	v2_tests diag_tests stage2_3_regressions stage6_1_tests stage6_1_hardening \
	stage6_2_tests stage6_2_repair_tests stage6_3_tests stage6_3_1_tests stage6_3_2_tests stage6_4_tests stage6_4_1_tests stage6_4_2_tests \
	gen12 reengineering_lab reengineering_lab_full open_ended_eval discovery_suite \
	invention_lab iter2_audit sanitize sanitize-build sanitize-stage1 sanitize-stage6_1 \
	sanitize-hardening sanitize-stage6_2 sanitize-stage6_2_repair sanitize-stage6_3 \
	sanitize-stage6_3_1 sanitize-stage6_3_2 sanitize-stage6_4 sanitize-stage6_4_1 sanitize-stage6_4_2 sanitize-v2 test clean \
	build-core build-tests build-experiments build-debug build-scalar build-sanitize \
	build-asan build-ubsan build-lsan \
	test-unit test-stage6 test-stage6-3 test-stage6-3-2 test-stage6-4 test-stage6-4-1 test-stage6-4-2 test-regression \
	test-debug test-scalar test-avx2 test-sanitize test-asan test-ubsan test-lsan test-all FORCE

all: build-core build-tests build-experiments test-regression

.SECONDARY:

FORCE:

$(REL_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(REL_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(REL_STAMP_VAL)' > $@

$(DEBUG_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(DEBUG_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(DEBUG_STAMP_VAL)' > $@

$(SCALAR_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(SCALAR_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(SCALAR_STAMP_VAL)' > $@

$(SAN_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(SAN_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(SAN_STAMP_VAL)' > $@

$(ASAN_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(ASAN_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(ASAN_STAMP_VAL)' > $@

$(UBSAN_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(UBSAN_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(UBSAN_STAMP_VAL)' > $@

$(LSAN_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(LSAN_STAMP_VAL)' | cmp -s - $@ || printf '%s\n' '$(LSAN_STAMP_VAL)' > $@

# --- Pattern Rules: Compilation ---

$(REL_OBJ_DIR)/%.o: src/%.cpp $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(REL_OBJ_DIR)/tests/%.o: tests/%.cpp $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(REL_OBJ_DIR)/experiments/%.o: experiments/%.cpp $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DEBUG_OBJ_DIR)/%.o: src/%.cpp $(DEBUG_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_CXXFLAGS) -c $< -o $@

$(DEBUG_OBJ_DIR)/tests/%.o: tests/%.cpp $(DEBUG_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_CXXFLAGS) -c $< -o $@

$(SCALAR_OBJ_DIR)/%.o: src/%.cpp $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) -c $< -o $@

$(SCALAR_OBJ_DIR)/tests/%.o: tests/%.cpp $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) -c $< -o $@

$(SAN_OBJ_DIR)/%.o: src/%.cpp $(SAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_CXXFLAGS) -c $< -o $@

$(SAN_OBJ_DIR)/tests/%.o: tests/%.cpp $(SAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/%.o: src/%.cpp $(ASAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/tests/%.o: tests/%.cpp $(ASAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(UBSAN_OBJ_DIR)/%.o: src/%.cpp $(UBSAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(UBSAN_CXXFLAGS) -c $< -o $@

$(UBSAN_OBJ_DIR)/tests/%.o: tests/%.cpp $(UBSAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(UBSAN_CXXFLAGS) -c $< -o $@

$(LSAN_OBJ_DIR)/%.o: src/%.cpp $(LSAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(LSAN_CXXFLAGS) -c $< -o $@

$(LSAN_OBJ_DIR)/tests/%.o: tests/%.cpp $(LSAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(LSAN_CXXFLAGS) -c $< -o $@

-include $(ALL_DEPS)

# --- Release AVX2 (or ARCH_MODE=scalar via build/rel_scalar/bin) Binaries ---

$(REL_BIN_DIR)/test_stage1_math: $(REL_OBJ_DIR)/tests/test_stage1_math.o $(STAGE1_CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(REL_LDFLAGS)

$(REL_BIN_DIR)/test_stage2_contracts: $(REL_OBJ_DIR)/tests/test_stage2_contracts.o $(STAGE1_CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(REL_LDFLAGS)

$(REL_BIN_DIR)/test_diagnostics: $(REL_OBJ_DIR)/tests/test_diagnostics.o $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -pthread $< $(CORE_OBJS) -o $@ $(REL_LDFLAGS) -pthread

$(REL_BIN_DIR)/iter2_reliability_audit: $(REL_OBJ_DIR)/experiments/iter2_reliability_audit.o $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -pthread $< $(CORE_OBJS) -o $@ $(REL_LDFLAGS) -pthread

$(REL_BIN_DIR)/exp_stage3_lab: $(REL_OBJ_DIR)/experiments/exp_stage3_lab.o $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(REL_LDFLAGS)

$(REL_BIN_DIR)/test_%: $(REL_OBJ_DIR)/tests/test_%.o $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(REL_LDFLAGS)

$(REL_BIN_DIR)/%: $(REL_OBJ_DIR)/experiments/%.o $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(REL_LDFLAGS)

# --- Debug (-O0 -g3) Binaries (Isolated build/debug_$(ARCH_MODE)/) ---

$(DEBUG_BIN_DIR)/test_stage1_math: $(DEBUG_OBJ_DIR)/tests/test_stage1_math.o $(DEBUG_STAGE1_OBJS) $(DEBUG_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_CXXFLAGS) $< $(DEBUG_STAGE1_OBJS) -o $@ $(DEBUG_LDFLAGS)

$(DEBUG_BIN_DIR)/test_%: $(DEBUG_OBJ_DIR)/tests/test_%.o $(DEBUG_CORE_OBJS) $(DEBUG_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_CXXFLAGS) $< $(DEBUG_CORE_OBJS) -o $@ $(DEBUG_LDFLAGS)

# --- Scalar (-mno-avx2) Binaries (Isolated build/scalar/bin/ + legacy build/bin/*_scalar links) ---

$(SCALAR_BIN_DIR)/test_stage1_math: $(SCALAR_OBJ_DIR)/tests/test_stage1_math.o $(SCALAR_STAGE1_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_STAGE1_OBJS) -o $@ $(SCALAR_LDFLAGS)

$(SCALAR_BIN_DIR)/test_%: $(SCALAR_OBJ_DIR)/tests/test_%.o $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(SCALAR_LDFLAGS)

$(SCALAR_OBJ_DIR)/experiments/%.o: experiments/%.cpp $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) -c $< -o $@

$(SCALAR_BIN_DIR)/phase1_1_5_backend_parity_lab: $(SCALAR_OBJ_DIR)/experiments/phase1_1_5_backend_parity_lab.o $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(SCALAR_LDFLAGS)

$(SCALAR_BIN_DIR)/phase1_1_6_scientific_closure_lab: $(SCALAR_OBJ_DIR)/experiments/phase1_1_6_scientific_closure_lab.o $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(SCALAR_LDFLAGS)

$(DEBUG_OBJ_DIR)/experiments/%.o: experiments/%.cpp $(DEBUG_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_CXXFLAGS) -c $< -o $@

$(DEBUG_BIN_DIR)/phase1_1_5_backend_parity_lab: $(DEBUG_OBJ_DIR)/experiments/phase1_1_5_backend_parity_lab.o $(DEBUG_CORE_OBJS) $(DEBUG_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(DEBUG_CXXFLAGS) $< $(DEBUG_CORE_OBJS) -o $@ $(DEBUG_LDFLAGS)

$(BIN_DIR)/test_%_scalar: $(SCALAR_BIN_DIR)/test_%
	@mkdir -p $(dir $@)
	ln -sf ../scalar/bin/test_$* $@

# --- Combined ASan+UBSan+LSan Binaries (Isolated build/san_$(ARCH_MODE)/bin/ + legacy _san links) ---

$(SAN_BIN_DIR)/test_%: $(SAN_OBJ_DIR)/tests/test_%.o $(SAN_OBJS) $(SAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_%$(SAN_BIN_SUFFIX): $(SAN_BIN_DIR)/test_%
	@mkdir -p $(dir $@)
	ln -sf ../$(SAN_DIR_TAG)/bin/test_$* $@

# --- Separate ASan-only, UBSan-only, LSan-only Binaries ---

$(ASAN_BIN_DIR)/test_%: $(ASAN_OBJ_DIR)/tests/test_%.o $(ASAN_OBJS) $(ASAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(ASAN_LDFLAGS) $< $(ASAN_OBJS) -o $@

$(UBSAN_BIN_DIR)/test_%: $(UBSAN_OBJ_DIR)/tests/test_%.o $(UBSAN_OBJS) $(UBSAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(UBSAN_LDFLAGS) $< $(UBSAN_OBJS) -o $@

$(LSAN_BIN_DIR)/test_%: $(LSAN_OBJ_DIR)/tests/test_%.o $(LSAN_OBJS) $(LSAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(LSAN_LDFLAGS) $< $(LSAN_OBJS) -o $@

# --- Modular Build Targets ---

REL_TEST_BINS := $(patsubst %,$(REL_BIN_DIR)/%,$(REL_TEST_NAMES))
EXP_BINS := $(patsubst %,$(REL_BIN_DIR)/%,$(EXP_NAMES))
DEBUG_TEST_BINS := $(DEBUG_BIN_DIR)/test_phase1_1_7_audit $(DEBUG_BIN_DIR)/test_phase1_1_6_closure $(DEBUG_BIN_DIR)/test_phase1_1_2_safety $(DEBUG_BIN_DIR)/test_phase1_mkb $(DEBUG_BIN_DIR)/test_phase0_p0_closure $(DEBUG_BIN_DIR)/test_stage6_5_validation $(DEBUG_BIN_DIR)/test_stage6_4_2_1_validity $(DEBUG_BIN_DIR)/test_stage6_4_2_causal_validation $(DEBUG_BIN_DIR)/test_stage6_4_1_structural_transfer $(DEBUG_BIN_DIR)/test_stage6_4_multihop_transfer $(DEBUG_BIN_DIR)/test_stage6_3_2_closed_loop $(DEBUG_BIN_DIR)/test_stage1_math
SCALAR_TEST_BINS := $(patsubst %,$(SCALAR_BIN_DIR)/%,$(SCALAR_TEST_NAMES))
SAN_TEST_BINS := $(patsubst tests/%.cpp,$(SAN_BIN_DIR)/%,$(SAN_TEST_SRCS))
ASAN_TEST_BINS := $(patsubst tests/%.cpp,$(ASAN_BIN_DIR)/%,$(SAN_TEST_SRCS))
UBSAN_TEST_BINS := $(patsubst tests/%.cpp,$(UBSAN_BIN_DIR)/%,$(SAN_TEST_SRCS))
LSAN_TEST_BINS := $(patsubst tests/%.cpp,$(LSAN_BIN_DIR)/%,$(SAN_TEST_SRCS))

build-core:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(REL_JOBS) $(CORE_OBJS)
else
	$(MAKE) --no-print-directory $(CORE_OBJS)
endif

build-tests:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(REL_JOBS) $(REL_TEST_BINS)
else
	$(MAKE) --no-print-directory $(REL_TEST_BINS)
endif

build-experiments:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(REL_JOBS) $(EXP_BINS)
else
	$(MAKE) --no-print-directory $(EXP_BINS)
endif

build-debug:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(REL_JOBS) $(DEBUG_TEST_BINS)
else
	$(MAKE) --no-print-directory $(DEBUG_TEST_BINS)
endif

build-scalar:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(REL_JOBS) $(SCALAR_TEST_BINS)
else
	$(MAKE) --no-print-directory $(SCALAR_TEST_BINS)
endif

build-sanitize sanitize-build:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(SAN_JOBS) $(SAN_TEST_BINS)
else
	$(MAKE) --no-print-directory $(SAN_TEST_BINS)
endif

build-asan:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(SAN_JOBS) $(ASAN_TEST_BINS)
else
	$(MAKE) --no-print-directory $(ASAN_TEST_BINS)
endif

build-ubsan:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(SAN_JOBS) $(UBSAN_TEST_BINS)
else
	$(MAKE) --no-print-directory $(UBSAN_TEST_BINS)
endif

build-lsan:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(SAN_JOBS) $(LSAN_TEST_BINS)
else
	$(MAKE) --no-print-directory $(LSAN_TEST_BINS)
endif

# --- Individual Legacy & Stage Targets ---

stage1: $(REL_BIN_DIR)/test_stage1_math
	./$(REL_BIN_DIR)/test_stage1_math

stage1_reliability: $(REL_BIN_DIR)/test_stage1_reliability
	./$(REL_BIN_DIR)/test_stage1_reliability

stage2: $(REL_BIN_DIR)/test_stage2_contracts
	./$(REL_BIN_DIR)/test_stage2_contracts

stage3: $(REL_BIN_DIR)/test_stage3_neural $(REL_BIN_DIR)/exp_stage3_lab
	./$(REL_BIN_DIR)/test_stage3_neural
	./$(REL_BIN_DIR)/exp_stage3_lab

stage4: $(REL_BIN_DIR)/test_stage4_memory
	./$(REL_BIN_DIR)/test_stage4_memory

stage5: $(REL_BIN_DIR)/test_stage5_reasoning
	./$(REL_BIN_DIR)/test_stage5_reasoning

stage6: $(REL_BIN_DIR)/test_stage6_simulation
	./$(REL_BIN_DIR)/test_stage6_simulation

stage7: $(REL_BIN_DIR)/red_queen_lab
	./$(REL_BIN_DIR)/red_queen_lab
	python3 scripts/verify_lab_logs.py

stage8: $(REL_BIN_DIR)/test_stage8_integration
	./$(REL_BIN_DIR)/test_stage8_integration

stage11: $(REL_BIN_DIR)/stage11_cognitive_audit
	./$(REL_BIN_DIR)/stage11_cognitive_audit
	python3 scripts/verify_lab_logs.py --stage11

v2_tests: $(REL_BIN_DIR)/test_v2_adaptive
	./$(REL_BIN_DIR)/test_v2_adaptive

diag_tests: $(REL_BIN_DIR)/test_diagnostics
	./$(REL_BIN_DIR)/test_diagnostics

stage2_3_regressions: $(REL_BIN_DIR)/test_stage2_3_regressions
	./$(REL_BIN_DIR)/test_stage2_3_regressions

stage6_1_tests: $(REL_BIN_DIR)/test_stage6_1_active_memory
	./$(REL_BIN_DIR)/test_stage6_1_active_memory

stage6_1_hardening: $(REL_BIN_DIR)/test_stage6_1_hardening
	./$(REL_BIN_DIR)/test_stage6_1_hardening

stage6_2_tests: $(REL_BIN_DIR)/test_stage6_2_continual_learning
	./$(REL_BIN_DIR)/test_stage6_2_continual_learning

stage6_2_repair_tests: $(REL_BIN_DIR)/test_stage6_2_integrity_repair
	./$(REL_BIN_DIR)/test_stage6_2_integrity_repair

stage6_3_tests: $(REL_BIN_DIR)/test_stage6_3_reasoning
	./$(REL_BIN_DIR)/test_stage6_3_reasoning

stage6_3_1_tests: $(REL_BIN_DIR)/test_stage6_3_1_hardening
	./$(REL_BIN_DIR)/test_stage6_3_1_hardening

stage6_3_2_tests: $(REL_BIN_DIR)/test_stage6_3_2_closed_loop
	./$(REL_BIN_DIR)/test_stage6_3_2_closed_loop

stage6_4_tests: $(REL_BIN_DIR)/test_stage6_4_multihop_transfer
	./$(REL_BIN_DIR)/test_stage6_4_multihop_transfer

stage6_4_1_tests: $(REL_BIN_DIR)/test_stage6_4_1_structural_transfer
	./$(REL_BIN_DIR)/test_stage6_4_1_structural_transfer

stage6_4_2_tests: $(REL_BIN_DIR)/test_stage6_4_2_causal_validation
	./$(REL_BIN_DIR)/test_stage6_4_2_causal_validation

reengineering_lab: $(REL_BIN_DIR)/reengineering_lab
	./$(REL_BIN_DIR)/reengineering_lab

reengineering_lab_full: $(REL_BIN_DIR)/reengineering_lab
	./$(REL_BIN_DIR)/reengineering_lab --full

open_ended_eval: $(REL_BIN_DIR)/open_ended_eval
	./$(REL_BIN_DIR)/open_ended_eval

discovery_suite: $(REL_BIN_DIR)/open_ended_discovery_suite
	./$(REL_BIN_DIR)/open_ended_discovery_suite

invention_lab: $(REL_BIN_DIR)/invention_and_emergence_lab
	./$(REL_BIN_DIR)/invention_and_emergence_lab

iter2_audit: $(REL_BIN_DIR)/iter2_reliability_audit
	./$(REL_BIN_DIR)/iter2_reliability_audit

gen12: $(REL_BIN_DIR)/generalization_suite_12cat
	./$(REL_BIN_DIR)/generalization_suite_12cat
	python3 scripts/verify_lab_logs.py --gen12

# --- Sanitizer Individual Targets ---

sanitize-stage1: $(SAN_BIN_DIR)/test_stage1_reliability
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage1_reliability

sanitize-stage6_1: $(SAN_BIN_DIR)/test_stage6_1_active_memory
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_1_active_memory

sanitize-hardening: $(SAN_BIN_DIR)/test_stage6_1_hardening
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_1_hardening

sanitize-stage6_2: $(SAN_BIN_DIR)/test_stage6_2_continual_learning
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_2_continual_learning

sanitize-stage6_2_repair: $(SAN_BIN_DIR)/test_stage6_2_integrity_repair
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_2_integrity_repair

sanitize-stage6_3: $(SAN_BIN_DIR)/test_stage6_3_reasoning
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_3_reasoning

sanitize-stage6_3_1: $(SAN_BIN_DIR)/test_stage6_3_1_hardening
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_3_1_hardening

sanitize-stage6_3_2: $(SAN_BIN_DIR)/test_stage6_3_2_closed_loop
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_3_2_closed_loop

sanitize-stage6_4: $(SAN_BIN_DIR)/test_stage6_4_multihop_transfer
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_4_multihop_transfer

sanitize-stage6_4_1: $(SAN_BIN_DIR)/test_stage6_4_1_structural_transfer
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_4_1_structural_transfer

sanitize-stage6_4_2: $(SAN_BIN_DIR)/test_stage6_4_2_causal_validation
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_stage6_4_2_causal_validation

sanitize-v2: $(SAN_BIN_DIR)/test_v2_adaptive
	$(SAN_ENV) ./$(SAN_BIN_DIR)/test_v2_adaptive

sanitize: test-sanitize

# --- Modular Verification Suite Targets ---

test-unit: build-tests
	@for bin in \
		$(REL_BIN_DIR)/test_stage1_math \
		$(REL_BIN_DIR)/test_stage1_reliability \
		$(REL_BIN_DIR)/test_stage2_contracts \
		$(REL_BIN_DIR)/test_stage3_neural \
		$(REL_BIN_DIR)/exp_stage3_lab \
		$(REL_BIN_DIR)/test_stage4_memory \
		$(REL_BIN_DIR)/test_stage5_reasoning \
		$(REL_BIN_DIR)/test_stage6_simulation \
		$(REL_BIN_DIR)/test_stage8_integration \
		$(REL_BIN_DIR)/test_v2_adaptive \
		$(REL_BIN_DIR)/test_diagnostics \
		$(REL_BIN_DIR)/test_stage2_3_regressions; do \
		echo "[RUN UNIT] $$bin"; \
		./$$bin || exit 1; \
	done

test-stage6: build-tests
	@for bin in \
		$(REL_BIN_DIR)/test_stage6_1_active_memory \
		$(REL_BIN_DIR)/test_stage6_1_hardening \
		$(REL_BIN_DIR)/test_stage6_2_continual_learning \
		$(REL_BIN_DIR)/test_stage6_2_integrity_repair; do \
		echo "[RUN STAGE6] $$bin"; \
		./$$bin || exit 1; \
	done

test-stage6-3: build-tests
	@for bin in \
		$(REL_BIN_DIR)/test_stage6_3_reasoning \
		$(REL_BIN_DIR)/test_stage6_3_1_hardening \
		$(REL_BIN_DIR)/test_stage6_3_2_closed_loop; do \
		echo "[RUN STAGE6.3] $$bin"; \
		./$$bin || exit 1; \
	done

test-stage6-3-2: $(REL_BIN_DIR)/test_stage6_3_2_closed_loop
	./$(REL_BIN_DIR)/test_stage6_3_2_closed_loop

test-stage6-4: $(REL_BIN_DIR)/test_stage6_4_multihop_transfer
	./$(REL_BIN_DIR)/test_stage6_4_multihop_transfer

test-stage6-4-1: $(REL_BIN_DIR)/test_stage6_4_1_structural_transfer
	./$(REL_BIN_DIR)/test_stage6_4_1_structural_transfer

test-stage6-4-2: $(REL_BIN_DIR)/test_stage6_4_2_causal_validation
	./$(REL_BIN_DIR)/test_stage6_4_2_causal_validation

test-regression: test-unit test-stage6 test-stage6-3 test-stage6-4 test-stage6-4-1 test-stage6-4-2

test-avx2:
	$(MAKE) --no-print-directory ARCH_MODE=avx2 test-regression

test-debug: build-debug
	@for bin in $(DEBUG_TEST_BINS); do \
		echo "[RUN DEBUG] $$bin"; \
		./$$bin || exit 1; \
	done

test-scalar: build-scalar
	@for bin in $(SCALAR_TEST_BINS); do \
		echo "[RUN SCALAR] $$bin"; \
		./$$bin || exit 1; \
	done

test-sanitize: build-sanitize
	@for bin in $(SAN_TEST_BINS); do \
		echo "[RUN SANITIZER] $$bin"; \
		$(SAN_ENV) ./$$bin || exit 1; \
	done

test-asan: build-asan
	@for bin in $(ASAN_TEST_BINS); do \
		echo "[RUN ASAN] $$bin"; \
		$(ASAN_ENV) ./$$bin || exit 1; \
	done

test-ubsan: build-ubsan
	@for bin in $(UBSAN_TEST_BINS); do \
		echo "[RUN UBSAN] $$bin"; \
		$(UBSAN_ENV) ./$$bin || exit 1; \
	done

test-lsan: build-lsan
	@for bin in $(LSAN_TEST_BINS); do \
		echo "[RUN LSAN] $$bin"; \
		$(LSAN_ENV) ./$$bin || exit 1; \
	done

test-all:
	python3 scripts/verify_runner.py --suite all

clean:
	rm -rf $(BUILD_DIR)
