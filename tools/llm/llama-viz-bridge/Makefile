# Zero-dependency Makefile for llama-viz-bridge
# Usage:
#   LLAMA_CPP_DIR=/path/to/llama.cpp make
# Optional overrides:
#   LLAMA_BUILD_DIR=/path/to/llama.cpp/build
#   CXX=clang++

CXX             ?= g++
CXXFLAGS        ?= -std=c++17 -O2 -Wall -Wextra -Wno-unused-function
LLAMA_CPP_DIR   ?=
LLAMA_BUILD_DIR ?= $(LLAMA_CPP_DIR)/build

TARGET          := llama-viz-bridge
SRC             := llama_viz_bridge.cpp

INCLUDES := -I$(LLAMA_CPP_DIR)/include -I$(LLAMA_CPP_DIR)/ggml/include
LIBDIRS  := -L$(LLAMA_BUILD_DIR)/bin -L$(LLAMA_BUILD_DIR)/src -L$(LLAMA_BUILD_DIR)/ggml/src
RPATHS   := -Wl,-rpath,$(LLAMA_BUILD_DIR)/bin -Wl,-rpath,$(LLAMA_BUILD_DIR)/src -Wl,-rpath,$(LLAMA_BUILD_DIR)/ggml/src
LIBS     := -lllama -lggml -lggml-base -lpthread -lm

.PHONY: all clean check-env

all: check-env $(TARGET)

check-env:
ifndef LLAMA_CPP_DIR
	$(error LLAMA_CPP_DIR is not set. Run: LLAMA_CPP_DIR=/path/to/llama.cpp make)
endif
	@test -f "$(LLAMA_CPP_DIR)/include/llama.h" || (echo "Error: $(LLAMA_CPP_DIR)/include/llama.h not found" && exit 1)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(SRC) -o $(TARGET) $(LIBDIRS) $(RPATHS) $(LIBS)

clean:
	rm -f $(TARGET)
