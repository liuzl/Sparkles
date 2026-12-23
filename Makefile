.DEFAULT_GOAL := all
CUDA_HOME ?= /usr/local/cuda-13.5
NVCC      := $(CUDA_HOME)/bin/nvcc
ARCH_FLAG := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := $(ARCH_FLAG) -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" -Isrc -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/compat:$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lpthread -ldl

BUILD_DIR        := build
CORE_BUILD       := $(BUILD_DIR)/core
ENGINE           := $(BUILD_DIR)/qwen4_engine
SERVER           := $(BUILD_DIR)/sparkles_server
TEST_BIN         := $(BUILD_DIR)/test_engine_parity
SERVING_TEST_BIN := $(BUILD_DIR)/test_serving_engine
VISION_TEST_BIN  := $(BUILD_DIR)/test_qwen4_vision
IMAGE_TEST_BIN   := $(BUILD_DIR)/test_sparkles_image
CXX              := g++
CXXFLAGS         := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread -Isrc

# Pure-C11 monitor CLI (zero-dependency, POSIX only)
CC         ?= gcc
CLI_CFLAGS := -O2 -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter -D_POSIX_C_SOURCE=200809L -Isrc/cli
CLI         := $(BUILD_DIR)/sparkles
CLI_SRCS    := src/cli/json_mini.c src/cli/osc7577.c src/cli/http_client.c src/cli/discovery.c src/cli/metrics.c src/cli/tui.c src/cli/sparkles_main.c
CLI_HDRS    := src/cli/sparkles_cli.h src/cli/json_mini.h src/cli/osc7577.h
CLI_OBJS    := $(patsubst src/cli/%.c,$(BUILD_DIR)/cli_%.o,$(CLI_SRCS))
CLI_TEST_BIN := $(BUILD_DIR)/test_sparkles_cli
CLI_LIB_SRCS := src/cli/json_mini.c src/cli/osc7577.c src/cli/http_client.c src/cli/discovery.c src/cli/metrics.c src/cli/tui.c

# Per-model bespoke backends (toggleable at build time; zero shared hot-path abstractions)
ENABLE_QWEN4    ?= 1
ENABLE_INKLING2 ?= 1
ENABLE_M5       ?= 1
ENABLE_GLIMMER  ?= 1

MODEL_BACKEND_OBJS  :=
MODEL_REGISTRY_DEPS :=
MODEL_REGISTRY_DEFS :=

ifeq ($(ENABLE_QWEN4),1)
include src/models/qwen4/model.mk
endif

ifeq ($(ENABLE_INKLING2),1)
include src/models/inkling2/model.mk
endif

ifeq ($(ENABLE_M5),1)
include src/models/m5/model.mk
endif

ifeq ($(ENABLE_GLIMMER),1)
include src/models/glimmer/model.mk
endif

CORE_HEADERS := \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	src/core/json_schema_grammar.h \
	src/core/kv_disk_store.h

# Serving shell headers — strictly model-agnostic (ZERO model-specific includes allowed!)
SERVING_HEADERS := \
	$(CORE_HEADERS) \
	src/cli/osc7577.h \
	src/sparkles_scheduler.h \
	src/sparkles_json.h \
	src/sparkles_jinja.h \
	src/sparkles_protocol_adapters.h

CLEF_HEADERS := src/core/sparkles_image.h src/clef_lane.h src/clef_schema.h src/clef_head.h
CORE_OBJS    := $(CORE_BUILD)/sparkles_registry.o $(CORE_BUILD)/json_schema_grammar.o
SERVING_OBJS := $(BUILD_DIR)/sparkles_scheduler.o $(BUILD_DIR)/cli_osc7577.o $(CORE_OBJS)

.PHONY: all server serve clean test test-serving test-cpu test-lm-head-q2 test-nvfp4-prefill test-vectors test-vectors-qwen4 test-vectors-inkling2 test-vectors-m5 test-vectors-glimmer test-quality-smoke test-quality-hard test-inkling2 test-m5 test-glimmer test-vision test-opencode-stress test-opencode-stress-quick test-opencode-stress-rex test-opencode-stress-quick-rex test-opencode-stress-selftest rex-showcase cli top test-cli

CANONICAL_MODEL  ?= models/qwen4_recipe_b_plus_h2.q4gb10
QWEN4_PLE_FP8    ?= models/qwen4_ple_fp8.bin
INKLING2_MODEL   ?= models/Inkling-2-Mini
M5_MODEL         ?= models/Mistral-5-Nano
GLIMMER_MODEL    ?= models/Muse-Glimmer-1.5-30B-NVFP4
PYTHON           ?= $(firstword $(wildcard venv-ref/bin/python ../venvs/venv-ref/bin/python) python3)
ARCH             ?= qwen4
MODEL            ?=
BASE_URL         ?= http://127.0.0.1:8000
QWEN4_VEC_FLAGS  ?= --ple-fp8-file $(QWEN4_PLE_FP8) --kv-nvfp4 --indexer-fp8 --gdn-state-bf16
INK2_VEC_FLAGS   ?= --dense-int8 --kv-fp8
M5_VEC_FLAGS     ?= --no-vision
GLIMMER_VEC_FLAGS ?= --no-vision
VECTOR_ARGS      ?=
EVAL_ARGS        ?=

ALL_TARGETS := $(SERVER) $(CLI)
ifeq ($(ENABLE_QWEN4),1)
ALL_TARGETS += $(ENGINE)
endif
ifeq ($(ENABLE_INKLING2),1)
ALL_TARGETS += $(INK2_ENGINE)
endif
ifeq ($(ENABLE_M5),1)
ALL_TARGETS += $(M5_ENGINE)
endif
ifeq ($(ENABLE_GLIMMER),1)
ALL_TARGETS += $(GLIMMER_ENGINE)
endif

all: $(ALL_TARGETS)

server: $(SERVER)

cli: $(CLI)

top: $(CLI)
	./$(CLI) top --attach

serve: $(SERVER)
	./$(SERVER) --model $(CANONICAL_MODEL)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(CORE_BUILD):
	@mkdir -p $(CORE_BUILD)

# Pure-C11 CLI objects
$(BUILD_DIR)/cli_%.o: src/cli/%.c $(CLI_HDRS) | $(BUILD_DIR)
	$(CC) $(CLI_CFLAGS) -c $< -o $@

$(CLI): $(CLI_OBJS) | $(BUILD_DIR)
	$(CC) $(CLI_CFLAGS) -o $@ $(CLI_OBJS)

# CLI unit tests: link all CLI modules except sparkles_main.c (which owns main())
$(CLI_TEST_BIN): tests/test_sparkles_cli.c $(CLI_LIB_SRCS) $(CLI_HDRS) | $(BUILD_DIR)
	$(CC) $(CLI_CFLAGS) -o $@ tests/test_sparkles_cli.c $(CLI_LIB_SRCS) -lpthread -lm

test-cli: $(CLI_TEST_BIN) $(CLI)
	./$(CLI_TEST_BIN)
	@echo "--- ASan+UBSan build ---"
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	    -std=c11 -Wall -Wextra -Wno-unused-parameter \
	    -D_POSIX_C_SOURCE=200809L -Isrc/cli \
	    -o $(BUILD_DIR)/test_sparkles_cli_asan \
	    tests/test_sparkles_cli.c $(CLI_LIB_SRCS) -lpthread -lm
	ASAN_OPTIONS=detect_leaks=1 ./$(BUILD_DIR)/test_sparkles_cli_asan
	@echo "--- E2E (Python) ---"
	$(PYTHON) tests/test_sparkles_top_e2e.py ./$(CLI)

$(CORE_BUILD)/sparkles_registry.o: src/core/sparkles_registry.cpp $(CORE_HEADERS) $(MODEL_REGISTRY_DEPS) Makefile | $(CORE_BUILD)
	$(CXX) $(CXXFLAGS) $(MODEL_REGISTRY_DEFS) -c $< -o $@

$(CORE_BUILD)/json_schema_grammar.o: src/core/json_schema_grammar.cpp src/core/json_schema_grammar.h src/core/sparkles_tokenizer.h src/sparkles_json.h Makefile | $(CORE_BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Compiled with ONLY -Isrc (no -Isrc/models/*) to enforce model-agnostic serving shell isolation!
$(BUILD_DIR)/sparkles_scheduler.o: src/sparkles_scheduler.cpp src/sparkles_scheduler.h src/core/sparkles_types.h src/core/sparkles_backend.h src/core/json_schema_grammar.h src/core/kv_disk_store.h Makefile | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

SPARKLES_VERSION  ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo "dev")
SPARKLES_COMMIT   ?= $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo "unknown")
SPARKLES_CUDA_VER ?= $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -n 1)
SPARKLES_VERSION_DEFS := \
	-DSPARKLES_VERSION_STR="\"$(SPARKLES_VERSION)\"" \
	-DSPARKLES_COMMIT_STR="\"$(SPARKLES_COMMIT)\"" \
	-DSPARKLES_CUDA_VERSION_STR="\"$(if $(SPARKLES_CUDA_VER),$(SPARKLES_CUDA_VER),unknown)\""

$(BUILD_DIR)/sparkles_server.o: src/sparkles_server.cpp $(SERVING_HEADERS) $(CLEF_HEADERS) Makefile | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SPARKLES_VERSION_DEFS) -DSPARKLES_ENABLE_CLEF=$(ENABLE_QWEN4) -c $< -o $@

$(SERVER): $(CLEF_OBJ) $(MODEL_BACKEND_OBJS) $(SERVING_OBJS) $(BUILD_DIR)/sparkles_server.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_engine_parity.o: tests/test_engine_parity.cu $(QWEN4_HOST_HEADERS) Makefile $(QWEN4_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(TEST_BIN): $(BUILD_DIR)/test_engine_parity.o $(QWEN4_ENGINE_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_serving_engine.o: tests/test_serving_engine.cu $(QWEN4_HOST_HEADERS) $(QWEN4_ADAPTER_HEADERS) $(SERVING_HEADERS) Makefile $(QWEN4_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(SERVING_TEST_BIN): $(BUILD_DIR)/test_serving_engine.o $(MODEL_BACKEND_OBJS) $(SERVING_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_qwen4_vision.o: tests/test_qwen4_vision.cu $(QWEN4_HOST_HEADERS) $(QWEN4_TOKENIZER_HEADERS) src/sparkles_json.h Makefile $(QWEN4_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(VISION_TEST_BIN): $(BUILD_DIR)/test_qwen4_vision.o $(QWEN4_ENGINE_OBJS) $(QWEN4_TOKENIZER_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(IMAGE_TEST_BIN): tests/test_sparkles_image.cpp src/core/sparkles_image.h $(CORE_HEADERS) Makefile | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ -ldl

$(BUILD_DIR)/test_json_schema_grammar: tests/test_json_schema_grammar.cpp $(CORE_BUILD)/json_schema_grammar.o src/core/json_schema_grammar.h src/core/sparkles_tokenizer.h src/sparkles_json.h src/models/m5/m5_tokenizer.cpp src/models/m5/m5_tokenizer.h src/models/m5/m5_unicode_tables.h Makefile | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc/models/m5 tests/test_json_schema_grammar.cpp $(CORE_BUILD)/json_schema_grammar.o src/models/m5/m5_tokenizer.cpp -o $@

$(BUILD_DIR)/quant_helper: tools/quant_helper.cu src/models/qwen4/q4gb10_format.h Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_lm_head_q2: tests/test_lm_head_q2.cu src/core/lm_head_q2.cuh src/core/sm121_primitives.cuh Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_sm121_nvfp4_prefill: tests/test_sm121_nvfp4_prefill.cu src/core/sm121_nvfp4_prefill.cuh src/core/sm121_primitives.cuh Makefile | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

test: $(TEST_BIN) $(ENGINE)
	./$(TEST_BIN)

test-serving: $(SERVING_TEST_BIN)
	./$(SERVING_TEST_BIN)

ifeq ($(ENABLE_QWEN4),1)
.PHONY: test-clef test-clef-ple-peer clef-vision-encode
test-clef-ple-peer: | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -UNDEBUG -I$(CUDA_HOME)/include tests/test_clef_ple_peer.cpp -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -o $(BUILD_DIR)/test-clef-ple-peer
	timeout 15 ./$(BUILD_DIR)/test-clef-ple-peer

clef-vision-encode: $(QWEN4_ENGINE_OBJS) $(QWEN4_TOKENIZER_OBJS) $(QWEN4_ADAPTER_OBJS) $(BUILD_DIR)/sparkles_scheduler.o $(CORE_BUILD)/json_schema_grammar.o
	$(CXX) $(CXXFLAGS) -O1 -DCLEF_TEST_VISION -ffunction-sections -fdata-sections -c tests/test_clef.cpp -o $(BUILD_DIR)/clef-vision-encode.o
	$(NVCC) $(ARCH_FLAG) $(BUILD_DIR)/clef-vision-encode.o $^ -Xlinker --gc-sections -o $(BUILD_DIR)/clef-vision-encode $(LDFLAGS)

test-clef: $(BUILD_DIR)/sparkles_scheduler.o $(QWEN4_TOKENIZER_OBJS) $(CORE_BUILD)/json_schema_grammar.o
	@test -f "$(CLEF_HF)/tiktoken.model" || { echo "Set CLEF_HF to the Clef-2 tokenizer directory"; exit 1; }
	$(CXX) $(CXXFLAGS) tests/test_clef_reuse.cpp -o $(BUILD_DIR)/test_clef_reuse
	./$(BUILD_DIR)/test_clef_reuse
	$(CXX) $(CXXFLAGS) -O1 -ffunction-sections -fdata-sections tests/test_clef.cpp $^ -Wl,--gc-sections -o $(BUILD_DIR)/clef-offline -ldl
	timeout 30 ./$(BUILD_DIR)/clef-offline "$(CLEF_HF)"
endif

test-lm-head-q2: $(BUILD_DIR)/test_lm_head_q2
	./$(BUILD_DIR)/test_lm_head_q2

test-nvfp4-prefill: $(BUILD_DIR)/test_sm121_nvfp4_prefill
	./$(BUILD_DIR)/test_sm121_nvfp4_prefill

test-cpu: $(IMAGE_TEST_BIN) $(BUILD_DIR)/test_json_schema_grammar $(if $(filter 1,$(ENABLE_QWEN4)),$(BUILD_DIR)/test_qwen4_bpe) $(if $(filter 1,$(ENABLE_M5)),$(BUILD_DIR)/test_m5_host) $(if $(filter 1,$(ENABLE_GLIMMER)),$(BUILD_DIR)/test_glimmer_host) test-opencode-stress-selftest test-cli
	./$(IMAGE_TEST_BIN)
	./$(BUILD_DIR)/test_json_schema_grammar
ifeq ($(ENABLE_QWEN4),1)
	./$(BUILD_DIR)/test_qwen4_bpe
endif
ifeq ($(ENABLE_M5),1)
	./$(BUILD_DIR)/test_m5_host
endif
ifeq ($(ENABLE_GLIMMER),1)
	./$(BUILD_DIR)/test_glimmer_host
endif
	$(PYTHON) tools/test_rex_board.py
	PYTHONPATH=. $(PYTHON) tools/svec_lab/test_svec_lab.py
	$(PYTHON) tools/eval_suite.py --self-test
	$(PYTHON) tests/test_logprob_vectors.py --self-test
	$(PYTHON) tests/test_docs_hygiene.py
	$(PYTHON) .agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --self-test

test-vectors: $(if $(filter inkling2,$(ARCH)),$(INK2_ENGINE),$(if $(filter m5,$(ARCH)),$(M5_ENGINE),$(if $(filter glimmer,$(ARCH)),$(GLIMMER_ENGINE),$(ENGINE))))
	$(PYTHON) tests/test_logprob_vectors.py --verify --arch $(ARCH) \
	  --model $(if $(MODEL),$(MODEL),$(if $(filter inkling2,$(ARCH)),$(INKLING2_MODEL),$(if $(filter m5,$(ARCH)),$(M5_MODEL),$(if $(filter glimmer,$(ARCH)),$(GLIMMER_MODEL),$(CANONICAL_MODEL))))) \
	  $(if $(VECTOR_ARGS),$(VECTOR_ARGS),--extra-args="$(if $(filter inkling2,$(ARCH)),$(INK2_VEC_FLAGS),$(if $(filter m5,$(ARCH)),$(M5_VEC_FLAGS),$(if $(filter glimmer,$(ARCH)),$(GLIMMER_VEC_FLAGS),$(QWEN4_VEC_FLAGS))))")

test-vectors-qwen4: $(ENGINE)
	$(PYTHON) tests/test_logprob_vectors.py --verify --arch qwen4 \
	  --model $(if $(MODEL),$(MODEL),$(CANONICAL_MODEL)) \
	  $(if $(VECTOR_ARGS),$(VECTOR_ARGS),--extra-args "$(QWEN4_VEC_FLAGS)")

test-vectors-inkling2: $(INK2_ENGINE)
	$(PYTHON) tests/test_logprob_vectors.py --verify --arch inkling2 \
	  --model $(if $(MODEL),$(MODEL),$(INKLING2_MODEL)) \
	  $(if $(VECTOR_ARGS),$(VECTOR_ARGS),--extra-args "$(INK2_VEC_FLAGS)")

test-vectors-m5: $(M5_ENGINE)
	$(PYTHON) tests/test_logprob_vectors.py --verify --arch m5 \
	  --model $(if $(MODEL),$(MODEL),$(M5_MODEL)) \
	  $(if $(VECTOR_ARGS),$(VECTOR_ARGS),--extra-args "$(M5_VEC_FLAGS)")

test-vectors-glimmer: $(GLIMMER_ENGINE)
	$(PYTHON) tests/test_logprob_vectors.py --verify --arch glimmer \
	  --model $(if $(MODEL),$(MODEL),$(GLIMMER_MODEL)) \
	  $(if $(VECTOR_ARGS),$(VECTOR_ARGS),--extra-args="$(GLIMMER_VEC_FLAGS)")

test-quality-smoke:
	$(PYTHON) tools/eval_suite.py --suite hard-smoke --server-url $(BASE_URL) --arch $(ARCH) $(EVAL_ARGS)

test-quality-hard:
	$(PYTHON) tools/eval_suite.py --suite hard --server-url $(BASE_URL) --arch $(ARCH) $(EVAL_ARGS)

test-inkling2: $(SERVER) $(BUILD_DIR)/test_dspark_parity
	./$(BUILD_DIR)/test_dspark_parity
	$(PYTHON) tests/test_inkling2_serving.py --server $(SERVER) --model $(INKLING2_MODEL)
	$(PYTHON) tests/test_inkling2_vision_e2e.py --server-bin $(SERVER) --model $(INKLING2_MODEL)

test-m5: $(BUILD_DIR)/test_m5_host $(BUILD_DIR)/test_m5_parity $(M5_ENGINE) $(SERVER)
	./$(BUILD_DIR)/test_m5_host
	@M5_TMP="$$(mktemp -d /tmp/sparkles_m5_parity_XXXXXX)"; \
	  trap 'rm -rf "$${M5_TMP}"' EXIT; \
	  $(PYTHON) tests/test_m5_reference.py --out-dir "$${M5_TMP}" && \
	  ./$(BUILD_DIR)/test_m5_parity "$${M5_TMP}"

test-glimmer: $(BUILD_DIR)/test_glimmer_host $(BUILD_DIR)/test_glimmer_parity $(GLIMMER_ENGINE) $(SERVER)
	./$(BUILD_DIR)/test_glimmer_host
	@GLIMMER_TMP="$$(mktemp -d /tmp/sparkles_glimmer_parity_XXXXXX)"; \
	  trap 'rm -rf "$${GLIMMER_TMP}"' EXIT; \
	  $(PYTHON) tests/test_glimmer_reference.py --out-dir "$${GLIMMER_TMP}" && \
	  ./$(BUILD_DIR)/test_glimmer_parity "$${GLIMMER_TMP}"

test-vision: $(SERVER)
ifeq ($(ARCH),inkling2)
	$(PYTHON) tests/test_inkling2_vision_e2e.py --server-bin $(SERVER) --model $(INKLING2_MODEL)
else ifeq ($(ARCH),glimmer)
	$(PYTHON) tests/test_glimmer_vision_e2e.py --server-bin $(SERVER) --model $(GLIMMER_MODEL)
else
	$(PYTHON) tests/test_vision_server_e2e.py
endif

SKILL_DIR       := .agents/skills/verify-sparkles-serving/scripts
STRESS_TIERS    ?= burst,128k,256k,1m
STRESS_SEED     ?= 42
STRESS_ARGS     ?=
SERVER_ARGS     ?= --zero-flag
QUICK_SRV_ARGS  ?= --max-batch 8 --max-ctx 16384 --kv-pages 0
BASELINE_URL    ?=
SAVE_BASELINE   ?=
COMPARE_BASELINE ?=
EVIDENCE_DIR    ?=
REX             ?= 0
REX_SESSION     ?= sparkles
WATCH_TUI       ?= 1
TUI_MODE        ?= grid
SHOWCASE_URL    ?= http://127.0.0.1:8000
SHOWCASE_ARGS   ?=

rex-showcase:
	python3 tools/rex_showcase.py --server-url $(SHOWCASE_URL) $(SHOWCASE_ARGS)

test-opencode-stress-selftest:
	python3 $(SKILL_DIR)/opencode_stress.py --self-test
	python3 $(SKILL_DIR)/rex_orch.py --self-test

test-opencode-stress-quick: $(SERVER)
	flock /tmp/qwen4_gpu.lock bash -euo pipefail -c '\
	  RUN_ID="opencode-stress-quick-$$(date +%Y%m%d-%H%M%S)-$$$$"; \
	  STATE_DIR="/tmp/sparkles-verify-state/$${RUN_ID}"; \
	  EVID_DIR="$(if $(EVIDENCE_DIR),$(EVIDENCE_DIR),/tmp/sparkles-verify-evidence/$${RUN_ID})"; \
	  mkdir -p "$${STATE_DIR}" "$${EVID_DIR}"; \
	  CLEANED=0; \
	  RC=0; \
	  cleanup() { \
	    if [[ "$${CLEANED}" == "0" ]]; then \
	      CLEANED=1; \
	      CEXTRA=(); \
	      if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	      $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"} || true; \
	    fi; \
	  }; \
	  trap cleanup EXIT INT TERM; \
	  LAUNCH_EXTRA=(); \
	  EXTRA=(); \
	  if [[ "$(REX)" == "1" ]]; then \
	    LAUNCH_EXTRA+=(--rex --rex-session "$(REX_SESSION)"); \
	    EXTRA+=(--rex --rex-session "$(REX_SESSION)" --tui-mode "$(TUI_MODE)"); \
	    if [[ "$(WATCH_TUI)" == "0" ]]; then EXTRA+=(--no-watch-tui); else EXTRA+=(--watch-tui); fi; \
	  fi; \
	  $(SKILL_DIR)/launch.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${LAUNCH_EXTRA[@]+"$${LAUNCH_EXTRA[@]}"} $(QUICK_SRV_ARGS); \
	  URL="$$(cat "$${STATE_DIR}/server.url")"; \
	  if [[ -n "$(BASELINE_URL)" ]]; then EXTRA+=(--baseline-url "$(BASELINE_URL)"); fi; \
	  if [[ -n "$(SAVE_BASELINE)" ]]; then EXTRA+=(--save-baseline "$(SAVE_BASELINE)"); fi; \
	  if [[ -n "$(COMPARE_BASELINE)" ]]; then EXTRA+=(--compare-baseline "$(COMPARE_BASELINE)"); fi; \
	  python3 $(SKILL_DIR)/drive.py --url "$${URL}" --state-dir "$${STATE_DIR}" \
	    --feature opencode-stress --quick --seed "$(STRESS_SEED)" \
	    --evidence-dir "$${EVID_DIR}" $${EXTRA[@]+"$${EXTRA[@]}"} $(STRESS_ARGS) || RC=$$?; \
	  CLEANED=1; \
	  CEXTRA=(); \
	  if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	  $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"}; \
	  exit $${RC}'

test-opencode-stress-quick-rex:
	$(MAKE) test-opencode-stress-quick REX=1

test-opencode-stress: $(SERVER)
	flock /tmp/qwen4_gpu.lock bash -euo pipefail -c '\
	  RUN_ID="opencode-stress-$$(date +%Y%m%d-%H%M%S)-$$$$"; \
	  STATE_DIR="/tmp/sparkles-verify-state/$${RUN_ID}"; \
	  EVID_DIR="$(if $(EVIDENCE_DIR),$(EVIDENCE_DIR),/tmp/sparkles-verify-evidence/$${RUN_ID})"; \
	  mkdir -p "$${STATE_DIR}" "$${EVID_DIR}"; \
	  CLEANED=0; \
	  RC=0; \
	  cleanup() { \
	    if [[ "$${CLEANED}" == "0" ]]; then \
	      CLEANED=1; \
	      CEXTRA=(); \
	      if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	      $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"} || true; \
	    fi; \
	  }; \
	  trap cleanup EXIT INT TERM; \
	  LAUNCH_EXTRA=(); \
	  EXTRA=(); \
	  if [[ "$(REX)" == "1" ]]; then \
	    LAUNCH_EXTRA+=(--rex --rex-session "$(REX_SESSION)"); \
	    EXTRA+=(--rex --rex-session "$(REX_SESSION)" --tui-mode "$(TUI_MODE)"); \
	    if [[ "$(WATCH_TUI)" == "0" ]]; then EXTRA+=(--no-watch-tui); else EXTRA+=(--watch-tui); fi; \
	  fi; \
	  $(SKILL_DIR)/launch.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${LAUNCH_EXTRA[@]+"$${LAUNCH_EXTRA[@]}"} $(SERVER_ARGS); \
	  URL="$$(cat "$${STATE_DIR}/server.url")"; \
	  if [[ -n "$(BASELINE_URL)" ]]; then EXTRA+=(--baseline-url "$(BASELINE_URL)"); fi; \
	  if [[ -n "$(SAVE_BASELINE)" ]]; then EXTRA+=(--save-baseline "$(SAVE_BASELINE)"); fi; \
	  if [[ -n "$(COMPARE_BASELINE)" ]]; then EXTRA+=(--compare-baseline "$(COMPARE_BASELINE)"); fi; \
	  python3 $(SKILL_DIR)/drive.py --url "$${URL}" --state-dir "$${STATE_DIR}" \
	    --feature opencode-stress --tiers "$(STRESS_TIERS)" --seed "$(STRESS_SEED)" \
	    --evidence-dir "$${EVID_DIR}" $${EXTRA[@]+"$${EXTRA[@]}"} $(STRESS_ARGS) || RC=$$?; \
	  CLEANED=1; \
	  CEXTRA=(); \
	  if [[ "$${RC}" != "0" ]]; then CEXTRA+=(--failed); fi; \
	  $(SKILL_DIR)/cleanup.sh --state-dir "$${STATE_DIR}" --evidence-dir "$${EVID_DIR}" $${CEXTRA[@]+"$${CEXTRA[@]}"}; \
	  exit $${RC}'

test-opencode-stress-rex:
	$(MAKE) test-opencode-stress REX=1

clean:
	rm -rf $(BUILD_DIR)
