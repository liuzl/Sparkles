# Bespoke Qwen4-35B-A3B SM121 CUDA backend build rules.
# Included from the root Makefile when ENABLE_QWEN4=1.

QWEN4_DIR   := src/models/qwen4
QWEN4_BUILD := $(BUILD_DIR)/models/qwen4
QWEN4_INC   := -Isrc/core -I$(QWEN4_DIR)
QWEN4_MK    := $(QWEN4_DIR)/model.mk

QWEN4_HOST_HEADERS := \
	src/core/sparkles_types.h \
	src/core/steering_svec.h \
	src/core/vmm_slab.h \
	$(QWEN4_DIR)/q4gb10_format.h \
	$(QWEN4_DIR)/qwen4_config.h \
	$(QWEN4_DIR)/qwen4_kernels.h \
	$(QWEN4_DIR)/kernels_qsa.h \
	$(QWEN4_DIR)/sidecar_format.h \
	$(QWEN4_DIR)/trellis_format.h \
	$(QWEN4_DIR)/kernels_moe_trellis.h \
	$(QWEN4_DIR)/kernels_dense_rht_nvfp4.h \
	$(QWEN4_DIR)/kernels_nvfp4_prefill_2term.h \
	$(QWEN4_DIR)/kernels_fp8_prefill_tc.h \
	$(QWEN4_DIR)/prefill_dispatch_opt.h \
	$(QWEN4_DIR)/kernels_lm_head_q2.h \
	$(QWEN4_DIR)/qwen4_tokenizer.h \
	$(QWEN4_DIR)/dflash2.h \
	$(QWEN4_DIR)/dspark16.h \
	$(QWEN4_DIR)/ple_disk.h \
	$(QWEN4_DIR)/qwen4_vision.h \
	src/core/suffix_draft.h

QWEN4_KERNEL_HEADERS := \
	src/core/sm121_primitives.cuh \
	$(QWEN4_DIR)/q4gb10_format.h \
	$(QWEN4_DIR)/qwen4_kernels.h \
	$(QWEN4_DIR)/kernels_qsa.h \
	$(QWEN4_DIR)/sidecar_format.h \
	$(QWEN4_DIR)/kernels_lm_head_q2.h \
	$(QWEN4_DIR)/qwen4_common.cuh

QWEN4_TOKENIZER_HEADERS := \
	src/core/sparkles_tokenizer.h \
	$(QWEN4_DIR)/qwen4_bpe.h \
	$(QWEN4_DIR)/qwen4_unicode_tables.h \
	src/sparkles_json.h

QWEN4_ADAPTER_HEADERS := \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	$(QWEN4_DIR)/q4gb10_format.h \
	$(QWEN4_DIR)/qwen4_config.h \
	$(QWEN4_DIR)/qwen4_bpe.h \
	$(QWEN4_DIR)/qwen4_backend.h

CLEF_OBJ := $(QWEN4_BUILD)/clef.o
$(CLEF_OBJ): $(QWEN4_DIR)/clef.cu src/clef_head.h $(QWEN4_DIR)/qwen4_backend.h $(QWEN4_HOST_HEADERS) $(QWEN4_TOKENIZER_HEADERS) Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

QWEN4_KERNEL_SRCS := \
	$(QWEN4_DIR)/kernels_decode.cu \
	$(QWEN4_DIR)/kernels_moe.cu \
	$(QWEN4_DIR)/kernels_moe_int3.cu \
	$(QWEN4_DIR)/kernels_moe_trellis.cu \
	$(QWEN4_DIR)/kernels_dense_rht_nvfp4.cu \
	$(QWEN4_DIR)/kernels_gdn_ple.cu \
	$(QWEN4_DIR)/kernels_qsa.cu \
	$(QWEN4_DIR)/kernels_prefill_hc.cu \
	$(QWEN4_DIR)/kernels_nvfp4_prefill_2term.cu \
	$(QWEN4_DIR)/kernels_fp8_prefill_tc.cu \
	$(QWEN4_DIR)/kernels_lm_head_q2.cu \
	$(QWEN4_DIR)/kernels_sampler.cu

# The deployment profile needs four pinned translation units, also for tests
# that link qwen4_engine.o directly. They have their own headers and symbols.
GDN_REF := $(QWEN4_BUILD)/compat
GDN_OBJECTS := $(addprefix $(GDN_REF)/,decode.o prefill_hc.o gdn_ple.o qsa.o)
$(GDN_REF)/.ready: tools/gdn_reference.py $(QWEN4_MK)
	python3 -B $< $(GDN_REF)
	touch $@

$(GDN_REF)/%.o: $(GDN_REF)/.ready Makefile
	$(NVCC) -I$(GDN_REF) $(NVCCFLAGS) -c $(GDN_REF)/kernels_$*.cu -o $@

QWEN4_KERNEL_OBJS    := $(patsubst $(QWEN4_DIR)/%.cu,$(QWEN4_BUILD)/%.o,$(QWEN4_KERNEL_SRCS))
QWEN4_ENGINE_OBJS    := $(QWEN4_BUILD)/qwen4_engine.o $(QWEN4_BUILD)/dflash2.o $(QWEN4_BUILD)/dspark16.o $(QWEN4_BUILD)/qwen4_vision.o $(QWEN4_KERNEL_OBJS) $(GDN_OBJECTS)
QWEN4_TOKENIZER_OBJS := $(QWEN4_BUILD)/qwen4_bpe.o
QWEN4_ADAPTER_OBJS   := $(QWEN4_BUILD)/qwen4_backend.o

MODEL_BACKEND_OBJS  += $(QWEN4_ENGINE_OBJS) $(QWEN4_TOKENIZER_OBJS) $(QWEN4_ADAPTER_OBJS)
MODEL_REGISTRY_DEPS += $(QWEN4_DIR)/qwen4_backend.h
MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_QWEN4=1

$(QWEN4_BUILD):
	@mkdir -p $(QWEN4_BUILD)

$(QWEN4_BUILD)/kernels_nvfp4_prefill_2term.o: $(QWEN4_DIR)/kernels_nvfp4_prefill_2term.cu $(QWEN4_DIR)/kernels_nvfp4_prefill_2term.h src/core/sm121_nvfp4_prefill.cuh src/core/sm121_primitives.cuh Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/kernels_dense_rht_nvfp4.o: $(QWEN4_DIR)/kernels_dense_rht_nvfp4.cu $(QWEN4_DIR)/kernels_dense_rht_nvfp4.h $(QWEN4_DIR)/sidecar_format.h src/core/sm121_nvfp4_prefill.cuh src/core/sm121_primitives.cuh Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/kernels_fp8_prefill_tc.o: $(QWEN4_DIR)/kernels_fp8_prefill_tc.cu $(QWEN4_DIR)/kernels_fp8_prefill_tc.h src/core/sm121_primitives.cuh Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/kernels_lm_head_q2.o: $(QWEN4_DIR)/kernels_lm_head_q2.cu $(QWEN4_DIR)/kernels_lm_head_q2.h src/core/lm_head_q2.cuh src/core/sm121_primitives.cuh Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/kernels_moe_trellis.o: $(QWEN4_DIR)/kernels_moe_trellis.cu $(QWEN4_DIR)/kernels_moe_trellis.h $(QWEN4_DIR)/trellis_format.h Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/kernels_%.o: $(QWEN4_DIR)/kernels_%.cu $(QWEN4_KERNEL_HEADERS) Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/dflash2.o: $(QWEN4_DIR)/dflash2.cu $(QWEN4_DIR)/dflash2.h $(QWEN4_DIR)/qwen4_config.h $(QWEN4_KERNEL_HEADERS) Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/dspark16.o: $(QWEN4_DIR)/dspark16.cu $(QWEN4_DIR)/dspark16.h $(QWEN4_DIR)/qwen4_config.h $(QWEN4_DIR)/q4gb10_format.h Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/qwen4_vision.o: $(QWEN4_DIR)/qwen4_vision.cu $(QWEN4_DIR)/qwen4_vision.h Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/qwen4_engine.o: $(QWEN4_DIR)/qwen4_engine.cu $(QWEN4_DIR)/load_workers.h $(QWEN4_DIR)/exact.h $(QWEN4_HOST_HEADERS) Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/main.o: $(QWEN4_DIR)/main.cu src/core/sparkles_types.h src/core/batch_cases.h src/sparkles_json.h $(QWEN4_DIR)/q4gb10_format.h $(QWEN4_DIR)/qwen4_config.h $(QWEN4_DIR)/qwen4_tokenizer.h $(QWEN4_DIR)/qwen4_bpe.h Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(NVCC) $(NVCCFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/qwen4_bpe.o: $(QWEN4_DIR)/qwen4_bpe.cpp $(QWEN4_TOKENIZER_HEADERS) Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_INC) -c $< -o $@

$(QWEN4_BUILD)/qwen4_backend.o: $(QWEN4_DIR)/qwen4_backend.cpp $(QWEN4_ADAPTER_HEADERS) Makefile $(QWEN4_MK) | $(QWEN4_BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_INC) -c $< -o $@

$(ENGINE): $(QWEN4_ENGINE_OBJS) $(QWEN4_TOKENIZER_OBJS) $(QWEN4_BUILD)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_qwen4_bpe: tests/test_qwen4_bpe.cpp $(QWEN4_DIR)/qwen4_bpe.cpp $(QWEN4_TOKENIZER_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(QWEN4_INC) tests/test_qwen4_bpe.cpp $(QWEN4_DIR)/qwen4_bpe.cpp -o $@
