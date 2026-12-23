# Bespoke Mistral 5 (Nano & Flash — NemotronShortcut) SM121 CUDA backend build rules.
# Included from the root Makefile when ENABLE_M5=1.

M5_DIR    := src/models/m5
M5_BUILD  := $(BUILD_DIR)/models/m5
M5_INC    := -Isrc/core -I$(M5_DIR)
M5_MK     := $(M5_DIR)/model.mk
M5_ENGINE := $(BUILD_DIR)/m5_engine

M5_HOST_HEADERS := \
	src/core/sparkles_types.h \
	src/core/suffix_draft.h \
	src/sparkles_json.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_kernels.h \
	$(M5_DIR)/m5_safetensors.h \
	$(M5_DIR)/m5_mtp.h \
	$(M5_DIR)/m5_vision.h \
	$(M5_DIR)/m5_engine_internal.h

M5_KERNEL_HEADERS := \
	src/core/sm121_primitives.cuh \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_kernels.h \
	$(M5_DIR)/m5_common.cuh

M5_TOKENIZER_HEADERS := \
	src/core/sparkles_tokenizer.h \
	src/sparkles_json.h \
	$(M5_DIR)/m5_unicode_tables.h \
	$(M5_DIR)/m5_tokenizer.h

M5_ADAPTER_HEADERS := \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_tokenizer.h \
	$(M5_DIR)/m5_vision.h \
	$(M5_DIR)/m5_backend.h

M5_VISION_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/sparkles_image.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_kernels.h \
	$(M5_DIR)/m5_safetensors.h \
	$(M5_DIR)/m5_vision.h

M5_KERNEL_SRCS := \
	$(M5_DIR)/kernels_core.cu \
	$(M5_DIR)/kernels_gdp.cu \
	$(M5_DIR)/kernels_attn.cu \
	$(M5_DIR)/kernels_moe.cu \
	$(M5_DIR)/kernels_prefill.cu

M5_KERNEL_OBJS    := $(patsubst $(M5_DIR)/%.cu,$(M5_BUILD)/%.o,$(M5_KERNEL_SRCS))
M5_ENGINE_OBJS    := \
	$(M5_BUILD)/m5_config.o \
	$(M5_BUILD)/m5_loader.o \
	$(M5_BUILD)/m5_engine.o \
	$(M5_BUILD)/m5_mtp.o \
	$(M5_BUILD)/m5_vision_cpu.o \
	$(M5_BUILD)/m5_vision.o \
	$(M5_KERNEL_OBJS)
M5_TOKENIZER_OBJS := $(M5_BUILD)/m5_tokenizer.o
M5_ADAPTER_OBJS   := $(M5_BUILD)/m5_backend.o

MODEL_BACKEND_OBJS  += $(M5_ENGINE_OBJS) $(M5_TOKENIZER_OBJS) $(M5_ADAPTER_OBJS)
MODEL_REGISTRY_DEPS += $(M5_DIR)/m5_backend.h
MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_M5=1

$(M5_BUILD):
	@mkdir -p $(M5_BUILD)

$(M5_BUILD)/kernels_%.o: $(M5_DIR)/kernels_%.cu $(M5_KERNEL_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_config.o: $(M5_DIR)/m5_config.cpp $(M5_DIR)/m5_config.h src/sparkles_json.h Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_loader.o: $(M5_DIR)/m5_loader.cu $(M5_HOST_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_engine.o: $(M5_DIR)/m5_engine.cu $(M5_HOST_HEADERS) src/core/lm_head_q2.cuh src/core/sm121_primitives.cuh Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_mtp.o: $(M5_DIR)/m5_mtp.cu $(M5_HOST_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_vision_cpu.o: $(M5_DIR)/m5_vision_cpu.cpp $(M5_DIR)/m5_vision.h src/core/sparkles_image.h Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_vision.o: $(M5_DIR)/m5_vision.cu $(M5_VISION_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_tokenizer.o: $(M5_DIR)/m5_tokenizer.cpp $(M5_TOKENIZER_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_backend.o: $(M5_DIR)/m5_backend.cpp $(M5_ADAPTER_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/main.o: $(M5_DIR)/main.cu $(M5_DIR)/m5_config.h $(M5_DIR)/m5_tokenizer.h src/core/batch_cases.h src/sparkles_json.h Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_ENGINE): $(M5_ENGINE_OBJS) $(M5_TOKENIZER_OBJS) $(M5_BUILD)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(M5_BUILD)/test_m5_parity.o: tests/test_m5_parity.cu $(M5_HOST_HEADERS) $(M5_DIR)/m5_tokenizer.h Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(BUILD_DIR)/test_m5_parity: $(M5_BUILD)/test_m5_parity.o $(M5_ENGINE_OBJS) $(M5_TOKENIZER_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_m5_host: tests/test_m5_host.cpp $(M5_DIR)/m5_config.cpp $(M5_DIR)/m5_tokenizer.cpp $(M5_DIR)/m5_vision_cpu.cpp src/core/json_schema_grammar.cpp $(M5_DIR)/m5_config.h $(M5_DIR)/m5_tokenizer.h $(M5_DIR)/m5_vision.h $(M5_DIR)/m5_safetensors.h src/core/json_schema_grammar.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(M5_INC) tests/test_m5_host.cpp $(M5_DIR)/m5_config.cpp $(M5_DIR)/m5_tokenizer.cpp $(M5_DIR)/m5_vision_cpu.cpp src/core/json_schema_grammar.cpp -o $@
