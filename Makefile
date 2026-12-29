CC ?= cc

CPPFLAGS ?= -Isrcs/includes
CFLAGS ?= -std=c11 -Wall -Wextra -Wpedantic -Werror -O2
LDFLAGS ?=
LDLIBS ?=

ifneq ($(findstring LIS_TESTING,$(CPPFLAGS)),)
$(error LIS_TESTING is reserved for the isolated testing object rule)
endif

# Per-TU AVX flags. Global CFLAGS stay generic so the binary loads on pre-AVX2
# hardware; -mavx2 -mfma -mf16c attach only to cpu_avx.o.
AVX_CFLAGS := -mavx2 -mfma -mf16c

# SIMD build switch. `make SIMD=off` drops cpu_avx.c from the link and defines
# LIS_DISABLE_AVX so cpu_dispatch.c compiles without referencing AVX symbols.
SIMD ?= on
ifeq ($(filter on off,$(SIMD)),)
$(error SIMD must be on or off, got "$(SIMD)")
endif

BUILD_DIR := srcs/libs
OBJ_DIR := $(BUILD_DIR)/obj
TESTING_OBJ_DIR := $(BUILD_DIR)/obj_testing
BIN := $(BUILD_DIR)/lis
BIN_PROVENANCE := $(BIN).lis-build.json
# Records of the settings the existing outputs were built with. Objects depend on
# COMPILE_CONFIG, binaries on LINK_CONFIG, and the sidecar on SOURCE_REVISION.
COMPILE_CONFIG := $(BUILD_DIR)/.compile-config
LINK_CONFIG := $(BUILD_DIR)/.link-config
SOURCE_REVISION := $(BUILD_DIR)/.source-revision
TEST_BIN := $(BUILD_DIR)/test_core
TEST_LOADER_BIN := $(BUILD_DIR)/test_loader
TEST_BACKEND_BIN := $(BUILD_DIR)/test_backend
TEST_CPU_AVX_BIN := $(BUILD_DIR)/test_cpu_avx
TEST_RUNTIME_BIN := $(BUILD_DIR)/test_runtime
TEST_CLI_BIN := $(BUILD_DIR)/test_cli
TEST_DRIVER_BIN := $(BUILD_DIR)/test_driver_internals
TEST_TOKENIZER_BIN := $(BUILD_DIR)/test_tokenizer
TEST_HF_IMPORT_BIN := $(BUILD_DIR)/test_hf_import
TEST_THREADING_BIN := $(BUILD_DIR)/test_threading
TEST_GOLDEN_BIN := $(BUILD_DIR)/test_golden

APP_SRCS := \
	srcs/cli/main.c \
	srcs/cli/cli.c \
	srcs/cli/driver.c

CORE_SRCS := \
	srcs/core/status.c \
	srcs/core/dtype.c \
	srcs/core/tensor.c \
	srcs/core/context.c \
	srcs/core/model.c \
	srcs/core/perf.c \
	srcs/core/artifact.c \
	srcs/core/checkpoint_digest.c \
	srcs/core/cpu_features.c \
	srcs/core/intra_layer_trace.c \
	srcs/core/trace.c \
	srcs/core/layer_trace.c

LOADER_SRCS := \
	srcs/loader/source.c \
	srcs/loader/safetensors.c \
	srcs/loader/config.c \
	srcs/loader/hf_model.c

BACKEND_SRCS := \
	srcs/backend/operator.c \
	srcs/backend/cpu_reference.c \
	srcs/backend/cpu_kernels_reference.c \
	srcs/backend/cpu_dispatch.c

ifeq ($(SIMD),off)
CPPFLAGS += -DLIS_DISABLE_AVX
else
BACKEND_SRCS += srcs/backend/cpu_avx.c
endif

RUNTIME_SRCS := \
	srcs/runtime/batch.c \
	srcs/runtime/kv_cache.c \
	srcs/runtime/runtime.c \
	srcs/runtime/llama.c \
	srcs/runtime/qwen3.c \
	srcs/runtime/thread_pool.c

TOKENIZER_SRCS := \
	srcs/tokenizer/token_ids.c \
	srcs/tokenizer/tokenizer.c \
	srcs/tokenizer/vocab.c \
	srcs/tokenizer/bpe.c \
	srcs/tokenizer/split.c \
	srcs/tokenizer/json_parse.c \
	srcs/tokenizer/hf_import.c

TEST_SRCS := \
	tests/core/test_core.c

TEST_LOADER_SRCS := \
	tests/loader/test_loader.c

TEST_BACKEND_SRCS := \
	tests/backend/test_backend.c

TEST_CPU_AVX_SRCS := \
	tests/backend/test_cpu_avx.c

TEST_RUNTIME_SRCS := \
	tests/runtime/test_runtime.c

TEST_CLI_SRCS := \
	tests/cli/test_cli.c

TEST_DRIVER_SRCS := \
	tests/cli/test_driver_internals.c

TEST_TOKENIZER_SRCS := \
	tests/tokenizer/test_tokenizer.c

TEST_HF_IMPORT_SRCS := \
	tests/tokenizer/test_hf_import.c

TEST_THREADING_SRCS := \
	tests/runtime/test_threading.c

TEST_GOLDEN_SRCS := \
	tests/golden/test_golden.c

# Production sources with LIS_TESTING hooks. verify-test-isolation confirms that
# this list names every such source.
TESTING_SRCS := \
	srcs/cli/driver.c \
	srcs/core/checkpoint_digest.c \
	srcs/runtime/runtime.c \
	srcs/runtime/llama.c

TEST_CONTROL_SRCS := \
	tests/support/lis_test_controls.c

APP_OBJS := $(APP_SRCS:%.c=$(OBJ_DIR)/%.o)
CORE_OBJS := $(CORE_SRCS:%.c=$(OBJ_DIR)/%.o)
LOADER_OBJS := $(LOADER_SRCS:%.c=$(OBJ_DIR)/%.o)
BACKEND_OBJS := $(BACKEND_SRCS:%.c=$(OBJ_DIR)/%.o)
RUNTIME_OBJS := $(RUNTIME_SRCS:%.c=$(OBJ_DIR)/%.o)
TOKENIZER_OBJS := $(TOKENIZER_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_OBJS := $(TEST_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_LOADER_OBJS := $(TEST_LOADER_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_BACKEND_OBJS := $(TEST_BACKEND_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_CPU_AVX_OBJS := $(TEST_CPU_AVX_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_RUNTIME_OBJS := $(TEST_RUNTIME_SRCS:%.c=$(TESTING_OBJ_DIR)/%.o)
TEST_CLI_OBJS := $(TEST_CLI_SRCS:%.c=$(TESTING_OBJ_DIR)/%.o)
TEST_DRIVER_OBJS := $(TEST_DRIVER_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_TOKENIZER_OBJS := $(TEST_TOKENIZER_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_HF_IMPORT_OBJS := $(TEST_HF_IMPORT_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_THREADING_OBJS := $(TEST_THREADING_SRCS:%.c=$(OBJ_DIR)/%.o)
TEST_GOLDEN_OBJS := $(TEST_GOLDEN_SRCS:%.c=$(OBJ_DIR)/%.o)

TEST_CONTROL_OBJS := $(TEST_CONTROL_SRCS:%.c=$(TESTING_OBJ_DIR)/%.o)
# Replace the production objects of TESTING_SRCS with their LIS_TESTING builds.
testing_objs = $(foreach src,$(1),$(if $(filter $(src),$(TESTING_SRCS)),\
	$(TESTING_OBJ_DIR),$(OBJ_DIR))/$(src:%.c=%.o))
TESTING_CORE_OBJS := $(call testing_objs,$(CORE_SRCS))
TESTING_RUNTIME_LIB_OBJS := $(call testing_objs,$(RUNTIME_SRCS))
TESTING_CLI_DRIVER_OBJS := \
	$(call testing_objs,$(filter-out srcs/cli/main.c,$(APP_SRCS)))
TESTING_AFFECTED_OBJS := $(TESTING_SRCS:%.c=$(TESTING_OBJ_DIR)/%.o)
OBJS := $(APP_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) \
	$(RUNTIME_OBJS) $(TEST_OBJS) $(TEST_LOADER_OBJS) $(TEST_BACKEND_OBJS) \
	$(TEST_CPU_AVX_OBJS) $(TEST_RUNTIME_OBJS) $(TOKENIZER_OBJS) \
	$(TEST_CLI_OBJS) $(TEST_DRIVER_OBJS) $(TEST_TOKENIZER_OBJS) \
	$(TEST_HF_IMPORT_OBJS) \
	$(TEST_THREADING_OBJS) $(TEST_GOLDEN_OBJS) $(TEST_CONTROL_OBJS) \
	$(TESTING_AFFECTED_OBJS)
DEPS := $(OBJS:.o=.d)

.PHONY: all build test docs clean bench verify verify-kernels verify-cli \
	verify-diff verify-test-isolation verify-tokenizer-ids verify-token-parity \
	verify-qwen3-sanity verify-perf-smoke verify-build-transitions \
	verify-golden-source FORCE

# Do not leave a partially written target behind after a failed recipe.
.DELETE_ON_ERROR:

# Default build/test do not require model artifacts. Model-backed validation
# and benchmarks are optional local/manual gates driven by explicit env vars.
# Examples:
#   make verify-qwen3-sanity VERIFY_QWEN3_MODEL=/path/to/qwen3-dense
#   make bench BENCH_MODEL=/path/to/plain-rope-llama
BENCH_MODEL ?=
VERIFY_MODEL ?=
VERIFY_CONFIG ?=
VERIFY_HF_TOKENIZER ?=
VERIFY_QWEN3_MODEL ?=
VERIFY_OUT_DIR ?= tests/verification
VERIFY_DIFF_OUT_DIR ?= .lis/verify
VERIFY_STAGE_TIMEOUT_SECONDS ?= 600
VERIFY_CONFIG_PATH = $(if $(strip $(VERIFY_MODEL)),$(if $(strip $(VERIFY_CONFIG)),$(VERIFY_CONFIG),$(VERIFY_MODEL)/config.json),)
VERIFY_HF_TOKENIZER_PATH = $(if $(strip $(VERIFY_MODEL)),$(if $(strip $(VERIFY_HF_TOKENIZER)),$(VERIFY_HF_TOKENIZER),$(VERIFY_MODEL)/tokenizer.json),)

all: build

build: $(BIN) $(BIN_PROVENANCE)

# $(call write_if_changed,command) runs the command on every build but replaces
# the target only when the output differs, so unchanged settings rebuild nothing.
define write_if_changed
@{ $(1); } > $@.tmp && \
	if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi
endef
shell_quote = '$(subst ','\'',$(1))'

$(COMPILE_CONFIG): FORCE | $(BUILD_DIR)
	$(call write_if_changed,$(CC) --version && printf '%s\n' \
		$(call shell_quote,CC=$(CC)) $(call shell_quote,CPPFLAGS=$(CPPFLAGS)) \
		$(call shell_quote,CFLAGS=$(CFLAGS)) \
		$(call shell_quote,AVX_CFLAGS=$(AVX_CFLAGS)))

$(LINK_CONFIG): FORCE | $(BUILD_DIR)
	$(call write_if_changed,$(CC) --version && printf '%s\n' \
		$(call shell_quote,CC=$(CC)) $(call shell_quote,LDFLAGS=$(LDFLAGS)) \
		$(call shell_quote,LDLIBS=$(LDLIBS)) $(call shell_quote,SIMD=$(SIMD)) \
		$(call shell_quote,OBJS=$(OBJS)) \
		$(call shell_quote,LOADER_TEST_WRAPS=$(LOADER_TEST_WRAPS)) \
		$(call shell_quote,THREAD_TEST_WRAPS=$(THREAD_TEST_WRAPS)) \
		$(call shell_quote,DRIVER_TEST_WRAPS=$(DRIVER_TEST_WRAPS)) \
		$(call shell_quote,GOLDEN_TEST_WRAPS=$(GOLDEN_TEST_WRAPS)))

$(SOURCE_REVISION): FORCE | $(BUILD_DIR)
	$(call write_if_changed,git rev-parse HEAD 2>/dev/null; \
		git status --porcelain --untracked-files=no -- Makefile srcs 2>/dev/null; true)

FORCE:

$(BIN): $(APP_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(TOKENIZER_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(APP_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(TOKENIZER_OBJS) $(LDLIBS) -lm -lpthread -o $@

$(BIN_PROVENANCE): $(BIN) $(COMPILE_CONFIG) $(LINK_CONFIG) $(SOURCE_REVISION) $(APP_SRCS) $(CORE_SRCS) $(LOADER_SRCS) $(BACKEND_SRCS) $(RUNTIME_SRCS) $(TOKENIZER_SRCS) $(wildcard srcs/includes/lis/*.h) Makefile tools/lis_verify/provenance.py
	PYTHONPATH=tools python3 -m lis_verify.provenance generate \
		--binary "$(BIN)" --output "$(BIN_PROVENANCE)" --source-root . \
		--compiler=$(call shell_quote,$(CC)) \
		--cppflags=$(call shell_quote,$(CPPFLAGS)) \
		--cflags=$(call shell_quote,$(CFLAGS)) \
		--ldflags=$(call shell_quote,$(LDFLAGS)) \
		--ldlibs=$(call shell_quote,$(LDLIBS) -lm -lpthread) --simd="$(SIMD)"

$(TEST_BIN): $(TEST_OBJS) $(CORE_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_OBJS) $(CORE_OBJS) $(LDLIBS) -o $@

# Inject allocation failures only into the loader test executable.
LOADER_TEST_WRAPS := malloc realloc free
$(TEST_LOADER_BIN): $(TEST_LOADER_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(foreach fn,$(LOADER_TEST_WRAPS),-Wl,--wrap=$(fn)) $(TEST_LOADER_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(LDLIBS) -o $@

$(TEST_BACKEND_BIN): $(TEST_BACKEND_OBJS) $(CORE_OBJS) $(BACKEND_OBJS) $(OBJ_DIR)/srcs/runtime/thread_pool.o $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_BACKEND_OBJS) $(CORE_OBJS) $(BACKEND_OBJS) $(OBJ_DIR)/srcs/runtime/thread_pool.o $(LDLIBS) -lm -lpthread -o $@

$(TEST_CPU_AVX_BIN): $(TEST_CPU_AVX_OBJS) $(CORE_OBJS) $(BACKEND_OBJS) $(OBJ_DIR)/srcs/runtime/thread_pool.o $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_CPU_AVX_OBJS) $(CORE_OBJS) $(BACKEND_OBJS) $(OBJ_DIR)/srcs/runtime/thread_pool.o $(LDLIBS) -lm -lpthread -o $@

$(TEST_RUNTIME_BIN): $(TEST_RUNTIME_OBJS) $(TEST_CONTROL_OBJS) $(TESTING_CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(TESTING_RUNTIME_LIB_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_RUNTIME_OBJS) $(TEST_CONTROL_OBJS) $(TESTING_CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(TESTING_RUNTIME_LIB_OBJS) $(LDLIBS) -lm -lpthread -o $@

$(TEST_CLI_BIN): $(TEST_CLI_OBJS) $(TEST_CONTROL_OBJS) $(TESTING_CLI_DRIVER_OBJS) $(TESTING_CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(TESTING_RUNTIME_LIB_OBJS) $(TOKENIZER_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_CLI_OBJS) $(TEST_CONTROL_OBJS) $(TESTING_CLI_DRIVER_OBJS) $(TESTING_CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(TESTING_RUNTIME_LIB_OBJS) $(TOKENIZER_OBJS) $(LDLIBS) -lm -lpthread -o $@

# The test source includes driver.c, so driver.o is not linked.
DRIVER_TEST_WRAPS := calloc fopen
$(TEST_DRIVER_BIN): $(TEST_DRIVER_OBJS) $(OBJ_DIR)/srcs/cli/cli.o $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(TOKENIZER_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(foreach fn,$(DRIVER_TEST_WRAPS),-Wl,--wrap=$(fn)) $(TEST_DRIVER_OBJS) $(OBJ_DIR)/srcs/cli/cli.o $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(TOKENIZER_OBJS) $(LDLIBS) -lm -lpthread -o $@

$(TEST_TOKENIZER_BIN): $(TEST_TOKENIZER_OBJS) $(CORE_OBJS) $(TOKENIZER_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_TOKENIZER_OBJS) $(CORE_OBJS) $(TOKENIZER_OBJS) $(LDLIBS) -lm -o $@

$(TEST_HF_IMPORT_BIN): $(TEST_HF_IMPORT_OBJS) $(CORE_OBJS) $(TOKENIZER_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(TEST_HF_IMPORT_OBJS) $(CORE_OBJS) $(TOKENIZER_OBJS) $(LDLIBS) -o $@ -lm

# Inject startup failures only into the threading test executable.
THREAD_TEST_WRAPS := calloc pthread_create pthread_join pthread_mutex_init \
	pthread_mutex_destroy pthread_cond_init pthread_cond_destroy
$(TEST_THREADING_BIN): $(TEST_THREADING_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(foreach fn,$(THREAD_TEST_WRAPS),-Wl,--wrap=$(fn)) $(TEST_THREADING_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(LDLIBS) -lm -lpthread -o $@

# Count vocabulary projections in the golden test executable.
GOLDEN_TEST_WRAPS := lis_matvec
$(TEST_GOLDEN_BIN): $(TEST_GOLDEN_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(LINK_CONFIG) | $(BUILD_DIR)
	$(CC) $(LDFLAGS) $(foreach fn,$(GOLDEN_TEST_WRAPS),-Wl,--wrap=$(fn)) $(TEST_GOLDEN_OBJS) $(CORE_OBJS) $(LOADER_OBJS) $(BACKEND_OBJS) $(RUNTIME_OBJS) $(LDLIBS) -lm -lpthread -o $@

$(OBJ_DIR)/%.o: %.c $(COMPILE_CONFIG) | $(OBJ_DIR)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(TESTING_OBJ_DIR)/%.o: %.c $(COMPILE_CONFIG) | $(TESTING_OBJ_DIR)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) -Itests/support -DLIS_TESTING $(CFLAGS) -MMD -MP -c $< -o $@

# Per-TU AVX flags. Only cpu_avx.c compiles with -mavx2 -mfma -mf16c so the
# rest of the binary is safe to load on pre-AVX2 hardware.
$(OBJ_DIR)/srcs/backend/cpu_avx.o: srcs/backend/cpu_avx.c $(COMPILE_CONFIG) | $(OBJ_DIR)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(AVX_CFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR) $(OBJ_DIR) $(TESTING_OBJ_DIR):
	mkdir -p $@

test: build $(TEST_BIN) $(TEST_LOADER_BIN) $(TEST_BACKEND_BIN) $(TEST_CPU_AVX_BIN) $(TEST_RUNTIME_BIN) $(TEST_CLI_BIN) $(TEST_DRIVER_BIN) $(TEST_TOKENIZER_BIN) $(TEST_HF_IMPORT_BIN) $(TEST_THREADING_BIN) $(TEST_GOLDEN_BIN) verify-test-isolation verify-golden-source verify-build-transitions
	$(BIN) --help >/dev/null
	$(TEST_BIN)
	$(TEST_LOADER_BIN)
	$(TEST_BACKEND_BIN)
	$(TEST_CPU_AVX_BIN)
	$(TEST_RUNTIME_BIN)
	$(TEST_CLI_BIN)
	$(TEST_DRIVER_BIN)
	$(TEST_TOKENIZER_BIN)
	$(TEST_HF_IMPORT_BIN)
	$(TEST_THREADING_BIN)
	$(TEST_GOLDEN_BIN)

verify: verify-kernels verify-cli

# Kernel verification is backend-neutral. The current implementation reuses
# the existing AVX diff binary behind this broader entry point.
verify-kernels: $(TEST_CPU_AVX_BIN)
	$(TEST_CPU_AVX_BIN)

verify-cli: $(TEST_CLI_BIN)
	$(TEST_CLI_BIN)

verify-diff: build
	@if [ -z "$(strip $(VERIFY_MODEL))" ]; then \
		printf '%s\n' "error: VERIFY_MODEL is required for $@. Set VERIFY_MODEL=/path/to/frozen-golden-model."; \
		exit 2; \
	fi
	PYTHONPATH=tools python3 -m lis_verify backend \
		--model "$(VERIFY_MODEL)" \
		--out "$(VERIFY_DIFF_OUT_DIR)" \
		--require-supported \
		--stage-timeout-seconds "$(VERIFY_STAGE_TIMEOUT_SECONDS)"

verify-test-isolation: $(BIN) $(TEST_RUNTIME_BIN) $(TEST_CLI_BIN)
	python3 tests/verification/check_p4_11_isolation.py \
		--production-bin $(BIN) \
		--test-cli-bin $(TEST_CLI_BIN) \
		--test-runtime-bin $(TEST_RUNTIME_BIN) \
		--production-obj-dir $(OBJ_DIR) \
		--testing-obj-dir $(TESTING_OBJ_DIR) \
		--source-root srcs \
		--testing-sources $(TESTING_SRCS)

# Recompute the reference logits and compare them with the committed header.
verify-golden-source:
	python3 tests/golden/generate_golden.py --check

# Builds in temporary copies; does not read or replace this tree's outputs.
verify-build-transitions:
	python3 tests/verification/check_build_transitions.py

# Compare token IDs with those recorded from the HuggingFace library.
verify-tokenizer-ids: $(TEST_HF_IMPORT_BIN)
	@if [ -z "$(strip $(VERIFY_MODEL))" ] || [ -z "$(strip $(VERIFY_QWEN3_MODEL))" ]; then \
		printf '%s\n' "error: VERIFY_MODEL and VERIFY_QWEN3_MODEL are required for $@. Set VERIFY_MODEL=/path/to/llama-3-instruct and VERIFY_QWEN3_MODEL=/path/to/qwen3-dense."; \
		exit 2; \
	fi
	LIS_TEST_LLAMA3_TOKENIZER="$(VERIFY_HF_TOKENIZER_PATH)" \
	LIS_TEST_QWEN3_TOKENIZER="$(VERIFY_QWEN3_MODEL)/tokenizer.json" \
		$(TEST_HF_IMPORT_BIN)

verify-token-parity: $(BIN)
	@if [ -z "$(strip $(VERIFY_MODEL))" ]; then \
		printf '%s\n' "error: VERIFY_MODEL is required for $@. Set VERIFY_MODEL=/path/to/plain-rope-llama."; \
		exit 2; \
	fi
	python3 tests/verification/run_token_parity.py \
		--bin $(BIN) \
		--model $(VERIFY_MODEL) \
		--config $(VERIFY_CONFIG_PATH) \
		--hf-tokenizer $(VERIFY_HF_TOKENIZER_PATH) \
		--out-json $(VERIFY_OUT_DIR)/token_parity_snapshot.json

verify-qwen3-sanity: $(BIN)
	@if [ -z "$(strip $(VERIFY_QWEN3_MODEL))" ]; then \
		printf '%s\n' "error: VERIFY_QWEN3_MODEL is required for $@. Set VERIFY_QWEN3_MODEL=/path/to/qwen3-dense."; \
		exit 2; \
	fi
	python3 tests/verification/run_qwen3_sanity.py \
		--bin $(BIN) \
		--model $(VERIFY_QWEN3_MODEL) \
		--out-json $(VERIFY_OUT_DIR)/qwen3_sanity_snapshot.json

verify-perf-smoke: $(BIN)
	@if [ -z "$(strip $(VERIFY_MODEL))" ]; then \
		printf '%s\n' "error: VERIFY_MODEL is required for $@. Set VERIFY_MODEL=/path/to/plain-rope-llama."; \
		exit 2; \
	fi
	python3 tests/perf/run_perf_matrix.py \
		--bin $(BIN) \
		--model $(VERIFY_MODEL) \
		--config $(VERIFY_CONFIG_PATH) \
		--hf-tokenizer $(VERIFY_HF_TOKENIZER_PATH) \
		--prompt-sizes short \
		--generates 1 \
		--threads 1 \
		--measured-runs 1 \
		--out-csv $(VERIFY_OUT_DIR)/perf_smoke.csv \
		--out-md $(VERIFY_OUT_DIR)/perf_smoke.md \
		--out-json $(VERIFY_OUT_DIR)/perf_smoke.json

docs:
	@printf 'Public documentation:\n'
	@printf '  docs/performance_measurement.md\n'
	@printf '  docs/repro_execution_artifacts.md\n'
	@printf '  docs/loader_format_scope.md\n'
	@printf '  docs/hf_tokenizer_compat.md\n'
	@printf '  docs/lis_verify_golden.md\n'
	@printf '  docs/verification_framework.md\n'
	@printf '  docs/precision_policy.md\n'
	@printf '  docs/qwen3_dense_scope.md\n'

bench: $(BIN)
	@if [ -z "$(strip $(BENCH_MODEL))" ]; then \
		printf '%s\n' "error: BENCH_MODEL is required for $@. Set BENCH_MODEL=/path/to/plain-rope-llama."; \
		exit 2; \
	fi
	python3 tests/perf/run_perf_matrix.py \
		--bin $(BIN) \
		--model $(BENCH_MODEL) \
		--config $(BENCH_MODEL)/config.json \
		--hf-tokenizer $(BENCH_MODEL)/tokenizer.json \
		--out-json tests/perf/results.json

clean:
	rm -rf $(OBJ_DIR) $(TESTING_OBJ_DIR) $(BIN) $(BIN_PROVENANCE) $(COMPILE_CONFIG) $(LINK_CONFIG) $(SOURCE_REVISION) $(TEST_BIN) $(TEST_LOADER_BIN) $(TEST_BACKEND_BIN) $(TEST_CPU_AVX_BIN) $(TEST_RUNTIME_BIN) $(TEST_CLI_BIN) $(TEST_DRIVER_BIN) $(TEST_TOKENIZER_BIN) $(TEST_HF_IMPORT_BIN) $(TEST_THREADING_BIN) $(TEST_GOLDEN_BIN)

-include $(DEPS)
