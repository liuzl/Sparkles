# Bespoke thinkingmachines/Inkling-2-Mini SM121 CUDA backend build rules.
# Included from the root Makefile when ENABLE_INKLING2=1.

INK2_DIR    := src/models/inkling2
INK2_BUILD  := $(BUILD_DIR)/models/inkling2
INK2_INC    := -Isrc/core -I$(INK2_DIR)
INK2_MK     := $(INK2_DIR)/model.mk
INK2_ENGINE := $(BUILD_DIR)/inkling2_engine

INK2_HOST_HEADERS := \
	src/core/sparkles_types.h \
	src/core/vmm_slab.h \
	src/sparkles_json.h \
	$(INK2_DIR)/inkling2_config.h \
	$(INK2_DIR)/inkling2_kernels.h \
	$(INK2_DIR)/inkling2_dense_quant.h \
	$(INK2_DIR)/inkling2_lm_head_q2.h \
	$(INK2_DIR)/inkling2_vision.h \
	$(INK2_DIR)/dspark.h

INK2_Q2_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/lm_head_q2.cuh \
	$(INK2_DIR)/inkling2_config.h \
	$(INK2_DIR)/inkling2_dense_quant.h \
	$(INK2_DIR)/inkling2_lm_head_q2.h

INK2_KERNEL_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/sm121_nvfp4_prefill.cuh \
	$(INK2_DIR)/inkling2_config.h \
	$(INK2_DIR)/inkling2_kernels.h \
	$(INK2_DIR)/inkling2_dense_quant.h \
	$(INK2_DIR)/inkling2_common.cuh

INK2_TOKENIZER_HEADERS := \
	src/core/sparkles_tokenizer.h \
	src/sparkles_json.h \
	$(INK2_DIR)/inkling2_tokenizer.h \
	$(INK2_DIR)/inkling2_unicode_tables.h

INK2_ADAPTER_HEADERS := \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	$(INK2_DIR)/inkling2_config.h \
	$(INK2_DIR)/inkling2_tokenizer.h \
	$(INK2_DIR)/inkling2_vision.h \
	$(INK2_DIR)/inkling2_backend.h

INK2_VISION_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/sparkles_image.h \
	src/sparkles_json.h \
	$(INK2_DIR)/inkling2_vision.h

INK2_KERNEL_SRCS := \
	$(INK2_DIR)/kernels_core.cu \
	$(INK2_DIR)/kernels_moe.cu \
	$(INK2_DIR)/kernels_dense_quant.cu

INK2_KERNEL_OBJS    := $(patsubst $(INK2_DIR)/%.cu,$(INK2_BUILD)/%.o,$(INK2_KERNEL_SRCS))
INK2_ENGINE_OBJS    := $(INK2_BUILD)/inkling2_engine.o $(INK2_BUILD)/inkling2_lm_head_q2.o $(INK2_BUILD)/dspark.o $(INK2_BUILD)/inkling2_vision.o $(INK2_KERNEL_OBJS)
INK2_TOKENIZER_OBJS := $(INK2_BUILD)/inkling2_tokenizer.o
INK2_ADAPTER_OBJS   := $(INK2_BUILD)/inkling2_backend.o

MODEL_BACKEND_OBJS  += $(INK2_ENGINE_OBJS) $(INK2_TOKENIZER_OBJS) $(INK2_ADAPTER_OBJS)
MODEL_REGISTRY_DEPS += $(INK2_DIR)/inkling2_backend.h
MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_INKLING2=1

$(INK2_BUILD):
	@mkdir -p $(INK2_BUILD)

$(INK2_BUILD)/kernels_%.o: $(INK2_DIR)/kernels_%.cu $(INK2_KERNEL_HEADERS) Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/dspark.o: $(INK2_DIR)/dspark.cu $(INK2_DIR)/dspark.h Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/inkling2_vision.o: $(INK2_DIR)/inkling2_vision.cu $(INK2_VISION_HEADERS) Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/inkling2_lm_head_q2.o: $(INK2_DIR)/inkling2_lm_head_q2.cu $(INK2_Q2_HEADERS) Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/inkling2_engine.o: $(INK2_DIR)/inkling2_engine.cu $(INK2_HOST_HEADERS) Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/main.o: $(INK2_DIR)/main.cu $(INK2_HOST_HEADERS) src/core/batch_cases.h $(INK2_DIR)/inkling2_tokenizer.h Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/inkling2_tokenizer.o: $(INK2_DIR)/inkling2_tokenizer.cpp $(INK2_TOKENIZER_HEADERS) Makefile $(INK2_MK) | $(INK2_BUILD)
	$(CXX) $(CXXFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_BUILD)/inkling2_backend.o: $(INK2_DIR)/inkling2_backend.cpp $(INK2_ADAPTER_HEADERS) Makefile $(INK2_MK) | $(INK2_BUILD)
	$(CXX) $(CXXFLAGS) $(INK2_INC) -c $< -o $@

$(INK2_ENGINE): $(INK2_ENGINE_OBJS) $(INK2_TOKENIZER_OBJS) $(INK2_BUILD)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(INK2_BUILD)/test_dspark_parity.o: $(INK2_DIR)/test_dspark_parity.cu $(INK2_DIR)/dspark.h Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(BUILD_DIR)/test_dspark_parity: $(INK2_BUILD)/test_dspark_parity.o $(INK2_BUILD)/dspark.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(INK2_BUILD)/test_inkling2_vision.o: $(INK2_DIR)/test_inkling2_vision.cu $(INK2_DIR)/inkling2_vision.h Makefile $(INK2_MK) | $(INK2_BUILD)
	$(NVCC) $(NVCCFLAGS) $(INK2_INC) -c $< -o $@

$(BUILD_DIR)/test_inkling2_vision: $(INK2_BUILD)/test_inkling2_vision.o $(INK2_BUILD)/inkling2_vision.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)
