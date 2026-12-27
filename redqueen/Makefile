CXX := g++
ARCH_MODE ?= avx2
ifeq ($(ARCH_MODE),scalar)
ARCH_FLAGS := -mno-avx2
else
ARCH_FLAGS := -mavx2
endif

REL_JOBS ?= 3
SAN_JOBS ?= 2
SAN_OPT ?= -O1
SAN_DEBUG ?= -g1

BASE_CXXFLAGS := -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -Iinclude
CXXFLAGS := $(BASE_CXXFLAGS) -MMD -MP -DRQ_COMPILER_FLAGS='"$(BASE_CXXFLAGS)"'
SCALAR_BASE_CXXFLAGS := -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude
SCALAR_CXXFLAGS := $(SCALAR_BASE_CXXFLAGS) -MMD -MP -DRQ_COMPILER_FLAGS='"$(SCALAR_BASE_CXXFLAGS)"'
LDFLAGS :=

BUILD_DIR := build
BIN_DIR := $(BUILD_DIR)/bin
REL_OBJ_DIR := $(BUILD_DIR)/rel_$(ARCH_MODE)/obj
SCALAR_OBJ_DIR := $(BUILD_DIR)/scalar/obj
SAN_DIR_TAG := san_$(ARCH_MODE)$(if $(filter -O0,$(SAN_OPT)),_o0,)
SAN_OBJ_DIR := $(BUILD_DIR)/$(SAN_DIR_TAG)/obj
SAN_BIN_SUFFIX := $(if $(filter -O0,$(SAN_OPT)),_o0_san,_san)

# Longest-processing-time-first ordering minimizes tail latency during parallel builds.
CORE_SRCS := \
	src/engine/red_queen_agent.cpp \
	src/reasoning/math_processor.cpp \
	src/simulation/world_model.cpp \
	src/diag/diagnostics.cpp \
	src/reasoning/mechanism_synthesizer.cpp \
	src/control/cognitive_controller.cpp \
	src/diag/replay.cpp \
	src/memory/associative_memory.cpp \
	src/reasoning/vsa_reasoning.cpp \
	src/reasoning/hypothesis_engine.cpp \
	src/diag/state_inspector.cpp \
	src/neural/cfc_cell.cpp \
	src/neural/predictive_coding.cpp \
	src/neural/eprop_rnn.cpp \
	src/memory/working_memory.cpp \
	src/learning/continual_learning.cpp \
	src/math/linalg.cpp

STAGE1_CORE_SRCS := src/math/linalg.cpp

STAGE1_CORE_OBJS := $(patsubst src/%.cpp,$(REL_OBJ_DIR)/%.o,$(STAGE1_CORE_SRCS))
CORE_OBJS := $(patsubst src/%.cpp,$(REL_OBJ_DIR)/%.o,$(CORE_SRCS))
DEPS := $(patsubst src/%.cpp,$(REL_OBJ_DIR)/%.d,$(CORE_SRCS))

SCALAR_STAGE1_OBJS := $(patsubst src/%.cpp,$(SCALAR_OBJ_DIR)/%.o,$(STAGE1_CORE_SRCS))
SCALAR_CORE_OBJS := $(patsubst src/%.cpp,$(SCALAR_OBJ_DIR)/%.o,$(CORE_SRCS))
SCALAR_DEPS := $(patsubst src/%.cpp,$(SCALAR_OBJ_DIR)/%.d,$(CORE_SRCS))

SAN_LDFLAGS := -std=c++20 $(SAN_OPT) $(SAN_DEBUG) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror $(ARCH_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer
SAN_CXXFLAGS := $(SAN_LDFLAGS) -Iinclude -MMD -MP
SAN_TEST_SRCS := \
	tests/test_stage6_3_2_closed_loop.cpp \
	tests/test_stage6_3_1_hardening.cpp \
	tests/test_stage6_3_reasoning.cpp \
	tests/test_stage6_2_integrity_repair.cpp \
	tests/test_stage6_2_continual_learning.cpp \
	tests/test_stage6_1_hardening.cpp \
	tests/test_stage6_1_active_memory.cpp \
	tests/test_v2_adaptive.cpp \
	tests/test_stage1_reliability.cpp

SAN_OBJS := $(patsubst src/%.cpp,$(SAN_OBJ_DIR)/%.o,$(CORE_SRCS))
SAN_TEST_OBJS := $(patsubst tests/%.cpp,$(SAN_OBJ_DIR)/tests/%.o,$(SAN_TEST_SRCS))
SAN_DEPS := $(patsubst src/%.cpp,$(SAN_OBJ_DIR)/%.d,$(CORE_SRCS)) \
            $(patsubst tests/%.cpp,$(SAN_OBJ_DIR)/tests/%.d,$(SAN_TEST_SRCS))
SAN_ENV := ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

REL_FLAGS_STAMP := $(REL_OBJ_DIR)/.flags
SCALAR_FLAGS_STAMP := $(SCALAR_OBJ_DIR)/.flags
SAN_FLAGS_STAMP := $(SAN_OBJ_DIR)/.flags

.PHONY: all stage1 stage1_reliability stage2 stage3 stage4 stage5 stage6 stage7 stage8 stage11 \
	v2_tests diag_tests stage2_3_regressions stage6_1_tests stage6_1_hardening \
	stage6_2_tests stage6_2_repair_tests stage6_3_tests stage6_3_1_tests stage6_3_2_tests \
	gen12 reengineering_lab reengineering_lab_full open_ended_eval discovery_suite \
	invention_lab iter2_audit sanitize sanitize-build sanitize-stage1 sanitize-stage6_1 \
	sanitize-hardening sanitize-stage6_2 sanitize-stage6_2_repair sanitize-stage6_3 \
	sanitize-stage6_3_1 sanitize-stage6_3_2 sanitize-v2 test clean \
	build-core build-tests build-experiments build-scalar build-sanitize \
	test-unit test-stage6 test-stage6-3 test-stage6-3-2 test-regression \
	test-scalar test-avx2 test-sanitize test-all FORCE

all: build-core build-tests build-experiments test-regression

FORCE:

$(REL_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@echo "$(BASE_CXXFLAGS)" | cmp -s - $@ || echo "$(BASE_CXXFLAGS)" > $@

$(SCALAR_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@echo "$(SCALAR_BASE_CXXFLAGS)" | cmp -s - $@ || echo "$(SCALAR_BASE_CXXFLAGS)" > $@

$(SAN_FLAGS_STAMP): FORCE
	@mkdir -p $(dir $@)
	@echo "$(SAN_LDFLAGS)" | cmp -s - $@ || echo "$(SAN_LDFLAGS)" > $@

$(REL_OBJ_DIR)/%.o: src/%.cpp $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(SCALAR_OBJ_DIR)/%.o: src/%.cpp $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) -c $< -o $@

$(SAN_OBJ_DIR)/%.o: src/%.cpp $(SAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_CXXFLAGS) -c $< -o $@

$(SAN_OBJ_DIR)/tests/%.o: tests/%.cpp $(SAN_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_CXXFLAGS) -c $< -o $@

-include $(DEPS) $(SCALAR_DEPS) $(SAN_DEPS)

# --- Release AVX2/Arch Test & Experiment Binaries ---

$(BIN_DIR)/test_stage1_math: tests/test_stage1_math.cpp $(STAGE1_CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage1_reliability: tests/test_stage1_reliability.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage2_contracts: tests/test_stage2_contracts.cpp $(STAGE1_CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage3_neural: tests/test_stage3_neural.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/exp_stage3_lab: experiments/exp_stage3_lab.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage4_memory: tests/test_stage4_memory.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage5_reasoning: tests/test_stage5_reasoning.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_simulation: tests/test_stage6_simulation.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage8_integration: tests/test_stage8_integration.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_v2_adaptive: tests/test_v2_adaptive.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_diagnostics: tests/test_diagnostics.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -pthread $< $(CORE_OBJS) -o $@ $(LDFLAGS) -pthread

$(BIN_DIR)/test_stage2_3_regressions: tests/test_stage2_3_regressions.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_1_active_memory: tests/test_stage6_1_active_memory.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_1_hardening: tests/test_stage6_1_hardening.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_2_continual_learning: tests/test_stage6_2_continual_learning.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_2_integrity_repair: tests/test_stage6_2_integrity_repair.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_reasoning: tests/test_stage6_3_reasoning.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_1_hardening: tests/test_stage6_3_1_hardening.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_2_closed_loop: tests/test_stage6_3_2_closed_loop.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/red_queen_lab: experiments/red_queen_lab.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/stage11_cognitive_audit: experiments/stage11_cognitive_audit.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/reengineering_lab: experiments/reengineering_lab.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/open_ended_eval: experiments/open_ended_eval.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/open_ended_discovery_suite: experiments/open_ended_discovery_suite.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/invention_and_emergence_lab: experiments/invention_and_emergence_lab.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/iter2_reliability_audit: experiments/iter2_reliability_audit.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -pthread $< $(CORE_OBJS) -o $@ $(LDFLAGS) -pthread

$(BIN_DIR)/generalization_suite_12cat: experiments/generalization_suite_12cat.cpp $(CORE_OBJS) $(REL_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

# --- Scalar (-mno-avx2) Binaries (Isolated Object Dir) ---

$(BIN_DIR)/test_stage1_math_scalar: tests/test_stage1_math.cpp $(SCALAR_STAGE1_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_STAGE1_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage1_reliability_scalar: tests/test_stage1_reliability.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_v2_adaptive_scalar: tests/test_v2_adaptive.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_1_active_memory_scalar: tests/test_stage6_1_active_memory.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_1_hardening_scalar: tests/test_stage6_1_hardening.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_2_continual_learning_scalar: tests/test_stage6_2_continual_learning.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_2_integrity_repair_scalar: tests/test_stage6_2_integrity_repair.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_reasoning_scalar: tests/test_stage6_3_reasoning.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_1_hardening_scalar: tests/test_stage6_3_1_hardening.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_2_closed_loop_scalar: tests/test_stage6_3_2_closed_loop.cpp $(SCALAR_CORE_OBJS) $(SCALAR_FLAGS_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(SCALAR_CXXFLAGS) $< $(SCALAR_CORE_OBJS) -o $@ $(LDFLAGS)

# --- Sanitizer Binaries (Isolated Object Dir, Parallel-Safe) ---

$(BIN_DIR)/test_%$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_%.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

# --- Modular Build Targets ---

REL_TEST_BINS := \
	$(BIN_DIR)/test_stage1_math \
	$(BIN_DIR)/test_stage1_reliability \
	$(BIN_DIR)/test_stage2_contracts \
	$(BIN_DIR)/test_stage3_neural \
	$(BIN_DIR)/exp_stage3_lab \
	$(BIN_DIR)/test_stage4_memory \
	$(BIN_DIR)/test_stage5_reasoning \
	$(BIN_DIR)/test_stage6_simulation \
	$(BIN_DIR)/test_stage8_integration \
	$(BIN_DIR)/test_v2_adaptive \
	$(BIN_DIR)/test_diagnostics \
	$(BIN_DIR)/test_stage2_3_regressions \
	$(BIN_DIR)/test_stage6_1_active_memory \
	$(BIN_DIR)/test_stage6_1_hardening \
	$(BIN_DIR)/test_stage6_2_continual_learning \
	$(BIN_DIR)/test_stage6_2_integrity_repair \
	$(BIN_DIR)/test_stage6_3_reasoning \
	$(BIN_DIR)/test_stage6_3_1_hardening \
	$(BIN_DIR)/test_stage6_3_2_closed_loop

EXP_BINS := \
	$(BIN_DIR)/red_queen_lab \
	$(BIN_DIR)/stage11_cognitive_audit \
	$(BIN_DIR)/reengineering_lab \
	$(BIN_DIR)/open_ended_eval \
	$(BIN_DIR)/open_ended_discovery_suite \
	$(BIN_DIR)/invention_and_emergence_lab \
	$(BIN_DIR)/iter2_reliability_audit \
	$(BIN_DIR)/generalization_suite_12cat

SCALAR_TEST_BINS := \
	$(BIN_DIR)/test_stage1_math_scalar \
	$(BIN_DIR)/test_stage1_reliability_scalar \
	$(BIN_DIR)/test_v2_adaptive_scalar \
	$(BIN_DIR)/test_stage6_1_active_memory_scalar \
	$(BIN_DIR)/test_stage6_1_hardening_scalar \
	$(BIN_DIR)/test_stage6_2_continual_learning_scalar \
	$(BIN_DIR)/test_stage6_2_integrity_repair_scalar \
	$(BIN_DIR)/test_stage6_3_reasoning_scalar \
	$(BIN_DIR)/test_stage6_3_1_hardening_scalar \
	$(BIN_DIR)/test_stage6_3_2_closed_loop_scalar

SAN_TEST_BINS := $(patsubst tests/%.cpp,$(BIN_DIR)/%$(SAN_BIN_SUFFIX),$(SAN_TEST_SRCS))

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

# --- Individual Legacy & Stage Targets ---

stage1: $(BIN_DIR)/test_stage1_math
	./$(BIN_DIR)/test_stage1_math

stage1_reliability: $(BIN_DIR)/test_stage1_reliability
	./$(BIN_DIR)/test_stage1_reliability

stage2: $(BIN_DIR)/test_stage2_contracts
	./$(BIN_DIR)/test_stage2_contracts

stage3: $(BIN_DIR)/test_stage3_neural $(BIN_DIR)/exp_stage3_lab
	./$(BIN_DIR)/test_stage3_neural
	./$(BIN_DIR)/exp_stage3_lab

stage4: $(BIN_DIR)/test_stage4_memory
	./$(BIN_DIR)/test_stage4_memory

stage5: $(BIN_DIR)/test_stage5_reasoning
	./$(BIN_DIR)/test_stage5_reasoning

stage6: $(BIN_DIR)/test_stage6_simulation
	./$(BIN_DIR)/test_stage6_simulation

stage7: $(BIN_DIR)/red_queen_lab
	./$(BIN_DIR)/red_queen_lab
	python3 scripts/verify_lab_logs.py

stage8: $(BIN_DIR)/test_stage8_integration
	./$(BIN_DIR)/test_stage8_integration

stage11: $(BIN_DIR)/stage11_cognitive_audit
	./$(BIN_DIR)/stage11_cognitive_audit
	python3 scripts/verify_lab_logs.py --stage11

v2_tests: $(BIN_DIR)/test_v2_adaptive
	./$(BIN_DIR)/test_v2_adaptive

diag_tests: $(BIN_DIR)/test_diagnostics
	./$(BIN_DIR)/test_diagnostics

stage2_3_regressions: $(BIN_DIR)/test_stage2_3_regressions
	./$(BIN_DIR)/test_stage2_3_regressions

stage6_1_tests: $(BIN_DIR)/test_stage6_1_active_memory
	./$(BIN_DIR)/test_stage6_1_active_memory

stage6_1_hardening: $(BIN_DIR)/test_stage6_1_hardening
	./$(BIN_DIR)/test_stage6_1_hardening

stage6_2_tests: $(BIN_DIR)/test_stage6_2_continual_learning
	./$(BIN_DIR)/test_stage6_2_continual_learning

stage6_2_repair_tests: $(BIN_DIR)/test_stage6_2_integrity_repair
	./$(BIN_DIR)/test_stage6_2_integrity_repair

stage6_3_tests: $(BIN_DIR)/test_stage6_3_reasoning
	./$(BIN_DIR)/test_stage6_3_reasoning

stage6_3_1_tests: $(BIN_DIR)/test_stage6_3_1_hardening
	./$(BIN_DIR)/test_stage6_3_1_hardening

stage6_3_2_tests: $(BIN_DIR)/test_stage6_3_2_closed_loop
	./$(BIN_DIR)/test_stage6_3_2_closed_loop

reengineering_lab: $(BIN_DIR)/reengineering_lab
	./$(BIN_DIR)/reengineering_lab

reengineering_lab_full: $(BIN_DIR)/reengineering_lab
	./$(BIN_DIR)/reengineering_lab --full

open_ended_eval: $(BIN_DIR)/open_ended_eval
	./$(BIN_DIR)/open_ended_eval

discovery_suite: $(BIN_DIR)/open_ended_discovery_suite
	./$(BIN_DIR)/open_ended_discovery_suite

invention_lab: $(BIN_DIR)/invention_and_emergence_lab
	./$(BIN_DIR)/invention_and_emergence_lab

iter2_audit: $(BIN_DIR)/iter2_reliability_audit
	./$(BIN_DIR)/iter2_reliability_audit

gen12: $(BIN_DIR)/generalization_suite_12cat
	./$(BIN_DIR)/generalization_suite_12cat
	python3 scripts/verify_lab_logs.py --gen12

# --- Sanitizer Individual Targets ---

sanitize-stage1: $(BIN_DIR)/test_stage1_reliability$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage1_reliability$(SAN_BIN_SUFFIX)

sanitize-stage6_1: $(BIN_DIR)/test_stage6_1_active_memory$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_1_active_memory$(SAN_BIN_SUFFIX)

sanitize-hardening: $(BIN_DIR)/test_stage6_1_hardening$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_1_hardening$(SAN_BIN_SUFFIX)

sanitize-stage6_2: $(BIN_DIR)/test_stage6_2_continual_learning$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_2_continual_learning$(SAN_BIN_SUFFIX)

sanitize-stage6_2_repair: $(BIN_DIR)/test_stage6_2_integrity_repair$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_2_integrity_repair$(SAN_BIN_SUFFIX)

sanitize-stage6_3: $(BIN_DIR)/test_stage6_3_reasoning$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_3_reasoning$(SAN_BIN_SUFFIX)

sanitize-stage6_3_1: $(BIN_DIR)/test_stage6_3_1_hardening$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_3_1_hardening$(SAN_BIN_SUFFIX)

sanitize-stage6_3_2: $(BIN_DIR)/test_stage6_3_2_closed_loop$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_3_2_closed_loop$(SAN_BIN_SUFFIX)

sanitize-v2: $(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX)

sanitize: test-sanitize

# --- Modular Verification Suite Targets ---

test-unit: build-tests
	./$(BIN_DIR)/test_stage1_math
	./$(BIN_DIR)/test_stage1_reliability
	./$(BIN_DIR)/test_stage2_contracts
	./$(BIN_DIR)/test_stage3_neural
	./$(BIN_DIR)/exp_stage3_lab
	./$(BIN_DIR)/test_stage4_memory
	./$(BIN_DIR)/test_stage5_reasoning
	./$(BIN_DIR)/test_stage6_simulation
	./$(BIN_DIR)/test_stage8_integration
	./$(BIN_DIR)/test_v2_adaptive
	./$(BIN_DIR)/test_diagnostics
	./$(BIN_DIR)/test_stage2_3_regressions

test-stage6: build-tests
	./$(BIN_DIR)/test_stage6_1_active_memory
	./$(BIN_DIR)/test_stage6_1_hardening
	./$(BIN_DIR)/test_stage6_2_continual_learning
	./$(BIN_DIR)/test_stage6_2_integrity_repair

test-stage6-3: build-tests
	./$(BIN_DIR)/test_stage6_3_reasoning
	./$(BIN_DIR)/test_stage6_3_1_hardening
	./$(BIN_DIR)/test_stage6_3_2_closed_loop

test-stage6-3-2: $(BIN_DIR)/test_stage6_3_2_closed_loop
	./$(BIN_DIR)/test_stage6_3_2_closed_loop

test-regression: test-unit test-stage6 test-stage6-3

test-avx2: test-regression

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

test-all:
	python3 scripts/verify_runner.py --suite all

test: test-unit stage6_1_tests stage7 stage11

clean:
	rm -rf $(BUILD_DIR)
