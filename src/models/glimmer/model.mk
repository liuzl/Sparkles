# Bespoke Muse-Glimmer-1.5-30B SM121 CUDA backend build rules.
# Included from the root Makefile when ENABLE_GLIMMER=1.

GLIMMER_DIR    := src/models/glimmer
GLIMMER_BUILD  := $(BUILD_DIR)/models/glimmer
GLIMMER_INC    := -Isrc/core -I$(GLIMMER_DIR)
GLIMMER_MK     := $(GLIMMER_DIR)/model.mk
GLIMMER_ENGINE := $(BUILD_DIR)/glimmer_engine

GLIMMER_HOST_HEADERS := \
	src/core/sparkles_types.h \
	src/core/suffix_draft.h \
	src/core/vmm_slab.h \
	src/sparkles_json.h \
	$(GLIMMER_DIR)/glimmer_config.h \
	$(GLIMMER_DIR)/glimmer_kernels.h \
	$(GLIMMER_DIR)/glimmer_safetensors.h \
	$(GLIMMER_DIR)/glimmer_dflash2.h \
	$(GLIMMER_DIR)/glimmer_vision.h \
	$(GLIMMER_DIR)/glimmer_engine.h

GLIMMER_KERNEL_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/sm121_nvfp4_prefill.cuh \
	src/core/lm_head_q2.cuh \
	$(GLIMMER_DIR)/glimmer_config.h \
	$(GLIMMER_DIR)/glimmer_kernels.h \
	$(GLIMMER_DIR)/glimmer_common.cuh

GLIMMER_TOKENIZER_HEADERS := \
	src/core/sparkles_tokenizer.h \
	src/sparkles_json.h \
	$(GLIMMER_DIR)/glimmer_unicode_tables.h \
	$(GLIMMER_DIR)/glimmer_tokenizer.h

GLIMMER_ADAPTER_HEADERS := \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	$(GLIMMER_DIR)/glimmer_config.h \
	$(GLIMMER_DIR)/glimmer_tokenizer.h \
	$(GLIMMER_DIR)/glimmer_vision.h \
	$(GLIMMER_DIR)/glimmer_backend.h

GLIMMER_VISION_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/sparkles_image.h \
	$(GLIMMER_DIR)/glimmer_config.h \
	$(GLIMMER_DIR)/glimmer_common.cuh \
	$(GLIMMER_DIR)/glimmer_safetensors.h \
	$(GLIMMER_DIR)/glimmer_vision.h

GLIMMER_KERNEL_SRCS := \
	$(GLIMMER_DIR)/kernels_core.cu \
	$(GLIMMER_DIR)/kernels_attn.cu

GLIMMER_KERNEL_OBJS    := $(patsubst $(GLIMMER_DIR)/%.cu,$(GLIMMER_BUILD)/%.o,$(GLIMMER_KERNEL_SRCS))
GLIMMER_ENGINE_OBJS    := \
	$(GLIMMER_BUILD)/glimmer_config.o \
	$(GLIMMER_BUILD)/glimmer_loader.o \
	$(GLIMMER_BUILD)/glimmer_dflash2.o \
	$(GLIMMER_BUILD)/glimmer_engine.o \
	$(GLIMMER_BUILD)/glimmer_vision_cpu.o \
	$(GLIMMER_BUILD)/glimmer_vision.o \
	$(GLIMMER_KERNEL_OBJS)
GLIMMER_TOKENIZER_OBJS := $(GLIMMER_BUILD)/glimmer_tokenizer.o
GLIMMER_ADAPTER_OBJS   := $(GLIMMER_BUILD)/glimmer_backend.o

MODEL_BACKEND_OBJS  += $(GLIMMER_ENGINE_OBJS) $(GLIMMER_TOKENIZER_OBJS) $(GLIMMER_ADAPTER_OBJS)
MODEL_REGISTRY_DEPS += $(GLIMMER_DIR)/glimmer_backend.h
MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_GLIMMER=1

$(GLIMMER_BUILD):
	@mkdir -p $(GLIMMER_BUILD)

$(GLIMMER_BUILD)/kernels_%.o: $(GLIMMER_DIR)/kernels_%.cu $(GLIMMER_KERNEL_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_config.o: $(GLIMMER_DIR)/glimmer_config.cpp $(GLIMMER_DIR)/glimmer_config.h src/sparkles_json.h Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(CXX) $(CXXFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_loader.o: $(GLIMMER_DIR)/glimmer_loader.cu $(GLIMMER_HOST_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_dflash2.o: $(GLIMMER_DIR)/glimmer_dflash2.cu $(GLIMMER_HOST_HEADERS) $(GLIMMER_KERNEL_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_engine.o: $(GLIMMER_DIR)/glimmer_engine.cu $(GLIMMER_HOST_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_vision_cpu.o: $(GLIMMER_DIR)/glimmer_vision_cpu.cpp $(GLIMMER_DIR)/glimmer_vision.h src/core/sparkles_image.h src/sparkles_json.h Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(CXX) $(CXXFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_vision.o: $(GLIMMER_DIR)/glimmer_vision.cu $(GLIMMER_VISION_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_tokenizer.o: $(GLIMMER_DIR)/glimmer_tokenizer.cpp $(GLIMMER_TOKENIZER_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(CXX) $(CXXFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/glimmer_backend.o: $(GLIMMER_DIR)/glimmer_backend.cpp $(GLIMMER_ADAPTER_HEADERS) Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(CXX) $(CXXFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_BUILD)/main.o: $(GLIMMER_DIR)/main.cu $(GLIMMER_DIR)/glimmer_config.h $(GLIMMER_DIR)/glimmer_tokenizer.h src/core/batch_cases.h src/sparkles_json.h Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(GLIMMER_ENGINE): $(GLIMMER_ENGINE_OBJS) $(GLIMMER_TOKENIZER_OBJS) $(GLIMMER_BUILD)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(GLIMMER_BUILD)/test_glimmer_parity.o: tests/test_glimmer_parity.cu $(GLIMMER_HOST_HEADERS) $(GLIMMER_DIR)/glimmer_tokenizer.h Makefile $(GLIMMER_MK) | $(GLIMMER_BUILD)
	$(NVCC) $(NVCCFLAGS) $(GLIMMER_INC) -c $< -o $@

$(BUILD_DIR)/test_glimmer_parity: $(GLIMMER_BUILD)/test_glimmer_parity.o $(GLIMMER_ENGINE_OBJS) $(GLIMMER_TOKENIZER_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_glimmer_host: tests/test_glimmer_host.cpp $(GLIMMER_DIR)/glimmer_config.cpp $(GLIMMER_DIR)/glimmer_tokenizer.cpp $(GLIMMER_DIR)/glimmer_vision_cpu.cpp $(GLIMMER_DIR)/glimmer_config.h $(GLIMMER_DIR)/glimmer_tokenizer.h $(GLIMMER_DIR)/glimmer_vision.h $(GLIMMER_DIR)/glimmer_safetensors.h src/core/sparkles_image.h src/core/batch_cases.h src/core/suffix_draft.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(GLIMMER_INC) tests/test_glimmer_host.cpp $(GLIMMER_DIR)/glimmer_config.cpp $(GLIMMER_DIR)/glimmer_tokenizer.cpp $(GLIMMER_DIR)/glimmer_vision_cpu.cpp -o $@
