CXX := g++
BASE_CXXFLAGS := -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude
CXXFLAGS := $(BASE_CXXFLAGS) -MMD -MP -DRQ_COMPILER_FLAGS='"$(BASE_CXXFLAGS)"'
LDFLAGS :=

BUILD_DIR := build
BIN_DIR := $(BUILD_DIR)/bin

CORE_SRCS := \
	src/math/linalg.cpp \
	src/neural/predictive_coding.cpp \
	src/neural/cfc_cell.cpp \
	src/neural/eprop_rnn.cpp \
	src/memory/working_memory.cpp \
	src/memory/associative_memory.cpp \
	src/reasoning/vsa_reasoning.cpp \
	src/reasoning/math_processor.cpp \
	src/reasoning/mechanism_synthesizer.cpp \
	src/reasoning/hypothesis_engine.cpp \
	src/control/cognitive_controller.cpp \
	src/simulation/world_model.cpp \
	src/diag/diagnostics.cpp \
	src/diag/state_inspector.cpp \
	src/diag/replay.cpp \
	src/learning/continual_learning.cpp \
	src/engine/red_queen_agent.cpp

STAGE1_CORE_SRCS := src/math/linalg.cpp

STAGE1_CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(STAGE1_CORE_SRCS))
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(CORE_SRCS))
DEPS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.d,$(CORE_SRCS))

.PHONY: all stage1 stage1_reliability stage2 stage3 stage4 stage5 stage6 stage7 stage8 stage11 v2_tests diag_tests stage2_3_regressions stage6_1_tests stage6_1_hardening stage6_2_tests stage6_2_repair_tests stage6_3_tests stage6_3_1_tests gen12 reengineering_lab reengineering_lab_full open_ended_eval discovery_suite invention_lab iter2_audit sanitize sanitize-build sanitize-stage1 sanitize-stage6_1 sanitize-hardening sanitize-stage6_2 sanitize-stage6_2_repair sanitize-stage6_3 sanitize-stage6_3_1 sanitize-v2 test clean

all: stage1 stage1_reliability stage2 stage3 stage4 stage5 stage6 stage7 stage8 v2_tests diag_tests stage2_3_regressions stage6_1_tests stage6_1_hardening stage6_2_tests stage6_2_repair_tests stage6_3_tests stage6_3_1_tests gen12 reengineering_lab open_ended_eval discovery_suite invention_lab iter2_audit

$(BUILD_DIR)/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

-include $(DEPS)

$(BIN_DIR)/test_stage1_math: tests/test_stage1_math.cpp $(STAGE1_CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage1_reliability: tests/test_stage1_reliability.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage2_contracts: tests/test_stage2_contracts.cpp $(STAGE1_CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage3_neural: tests/test_stage3_neural.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/exp_stage3_lab: experiments/exp_stage3_lab.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage4_memory: tests/test_stage4_memory.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage5_reasoning: tests/test_stage5_reasoning.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_simulation: tests/test_stage6_simulation.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage8_integration: tests/test_stage8_integration.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_v2_adaptive: tests/test_v2_adaptive.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_diagnostics: tests/test_diagnostics.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -pthread $< $(CORE_OBJS) -o $@ $(LDFLAGS) -pthread

$(BIN_DIR)/test_stage2_3_regressions: tests/test_stage2_3_regressions.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_1_active_memory: tests/test_stage6_1_active_memory.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_1_hardening: tests/test_stage6_1_hardening.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_2_continual_learning: tests/test_stage6_2_continual_learning.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_2_integrity_repair: tests/test_stage6_2_integrity_repair.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_reasoning: tests/test_stage6_3_reasoning.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage6_3_1_hardening: tests/test_stage6_3_1_hardening.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/red_queen_lab: experiments/red_queen_lab.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/stage11_cognitive_audit: experiments/stage11_cognitive_audit.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/reengineering_lab: experiments/reengineering_lab.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/open_ended_eval: experiments/open_ended_eval.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/open_ended_discovery_suite: experiments/open_ended_discovery_suite.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/invention_and_emergence_lab: experiments/invention_and_emergence_lab.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/iter2_reliability_audit: experiments/iter2_reliability_audit.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -pthread $< $(CORE_OBJS) -o $@ $(LDFLAGS) -pthread

$(BIN_DIR)/generalization_suite_12cat: experiments/generalization_suite_12cat.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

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

SAN_OPT ?= -O1
SAN_JOBS ?= 3
SAN_DEBUG ?= -g1
SAN_LDFLAGS := -std=c++20 $(SAN_OPT) $(SAN_DEBUG) -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer
SAN_CXXFLAGS := $(SAN_LDFLAGS) -Iinclude -MMD -MP
SAN_OBJ_DIR := $(BUILD_DIR)/obj_san$(if $(filter -O0,$(SAN_OPT)),_o0,)
SAN_BIN_SUFFIX := $(if $(filter -O0,$(SAN_OPT)),_o0_san,_san)
# Longest-processing-time-first ordering eliminates idle cores waiting on heavy TUs.
SAN_CORE_SRCS := \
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
SAN_TEST_SRCS := \
	tests/test_v2_adaptive.cpp \
	tests/test_stage1_reliability.cpp \
	tests/test_stage6_1_active_memory.cpp \
	tests/test_stage6_1_hardening.cpp \
	tests/test_stage6_2_continual_learning.cpp \
	tests/test_stage6_2_integrity_repair.cpp \
	tests/test_stage6_3_reasoning.cpp \
	tests/test_stage6_3_1_hardening.cpp
SAN_OBJS := $(patsubst src/%.cpp,$(SAN_OBJ_DIR)/%.o,$(SAN_CORE_SRCS))
SAN_TEST_OBJS := $(patsubst tests/%.cpp,$(SAN_OBJ_DIR)/tests/%.o,$(SAN_TEST_SRCS))
SAN_DEPS := $(patsubst src/%.cpp,$(SAN_OBJ_DIR)/%.d,$(SAN_CORE_SRCS)) \
            $(patsubst tests/%.cpp,$(SAN_OBJ_DIR)/tests/%.d,$(SAN_TEST_SRCS))
SAN_ENV := ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

-include $(SAN_DEPS)

$(SAN_OBJ_DIR)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_CXXFLAGS) -c $< -o $@

$(SAN_OBJ_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_CXXFLAGS) -c $< -o $@

$(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_v2_adaptive.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage1_reliability$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage1_reliability.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage6_1_active_memory$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage6_1_active_memory.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage6_1_hardening$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage6_1_hardening.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage6_2_continual_learning$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage6_2_continual_learning.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage6_2_integrity_repair$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage6_2_integrity_repair.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage6_3_reasoning$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage6_3_reasoning.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

$(BIN_DIR)/test_stage6_3_1_hardening$(SAN_BIN_SUFFIX): $(SAN_OBJ_DIR)/tests/test_stage6_3_1_hardening.o $(SAN_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SAN_LDFLAGS) $< $(SAN_OBJS) -o $@

sanitize-build: $(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage1_reliability$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage6_1_active_memory$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage6_1_hardening$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage6_2_continual_learning$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage6_2_integrity_repair$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage6_3_reasoning$(SAN_BIN_SUFFIX) $(BIN_DIR)/test_stage6_3_1_hardening$(SAN_BIN_SUFFIX)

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

sanitize-v2: $(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX)

# Use -j$(SAN_JOBS) automatically when invoked without an explicit -j flag so clean builds avoid timeouts.
sanitize:
ifeq (,$(filter -j%,$(MAKEFLAGS)))
	$(MAKE) --no-print-directory -j$(SAN_JOBS) sanitize-build
else
	$(MAKE) --no-print-directory sanitize-build
endif
	$(SAN_ENV) ./$(BIN_DIR)/test_stage1_reliability$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_1_active_memory$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_1_hardening$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_stage6_2_continual_learning$(SAN_BIN_SUFFIX)
	$(SAN_ENV) ./$(BIN_DIR)/test_v2_adaptive$(SAN_BIN_SUFFIX)

test: stage1 stage1_reliability stage2 stage3 stage4 stage5 stage6 stage8 v2_tests diag_tests stage2_3_regressions stage6_1_tests stage7 stage11

clean:
	rm -rf $(BUILD_DIR)
