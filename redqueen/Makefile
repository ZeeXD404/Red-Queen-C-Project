CXX := g++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma -Iinclude
LDFLAGS :=

BUILD_DIR := build
BIN_DIR := $(BUILD_DIR)/bin

CORE_SRCS := \
	src/math/linalg.cpp \
	src/neural/predictive_coding.cpp \
	src/neural/cfc_cell.cpp \
	src/neural/eprop_rnn.cpp

STAGE1_CORE_SRCS := src/math/linalg.cpp

STAGE1_CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(STAGE1_CORE_SRCS))
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(CORE_SRCS))

.PHONY: all stage1 stage3 test clean

all: stage1 stage3

$(BUILD_DIR)/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR)/test_stage1_math: tests/test_stage1_math.cpp $(STAGE1_CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage2_contracts: tests/test_stage2_contracts.cpp $(STAGE1_CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(STAGE1_CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_stage3_neural: tests/test_stage3_neural.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/exp_stage3_lab: experiments/exp_stage3_lab.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(CORE_OBJS) -o $@ $(LDFLAGS)

stage1: $(BIN_DIR)/test_stage1_math
	./$(BIN_DIR)/test_stage1_math

stage2: $(BIN_DIR)/test_stage2_contracts
	./$(BIN_DIR)/test_stage2_contracts

stage3: $(BIN_DIR)/test_stage3_neural $(BIN_DIR)/exp_stage3_lab
	./$(BIN_DIR)/test_stage3_neural
	./$(BIN_DIR)/exp_stage3_lab

test: stage1 stage2 stage3

clean:
	rm -rf $(BUILD_DIR)
