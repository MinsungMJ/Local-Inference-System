/*
 * Compare LIS logits with values computed by generate_golden.py, which
 * shares no code with LIS. The model goes through the real loader, so config
 * parsing, tensor mapping, prefill, KV cache, and decode are all covered.
 */
#define _POSIX_C_SOURCE 200809L

#include "golden_data.h"

#include "lis/backend.h"
#include "lis/cpu_features.h"
#include "lis/cpu_ops.h"
#include "lis/layer_trace.h"
#include "lis/loader.h"
#include "lis/runtime.h"
#include "lis/status.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MODEL_DIR "srcs/libs/test_golden_model"
#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

enum { MAX_TENSORS = 64 };

/* Weight kinds, in the order used by the generator. */
enum {
    EMBED, INPUT_NORM, Q, K, V, O, POST_NORM, GATE, UP, DOWN, FINAL_NORM,
    LM_HEAD, Q_NORM, K_NORM
};

typedef struct {
    char name[80];
    size_t kind;
    size_t layer;
    size_t rows;
    size_t cols; /* 0 for a vector */
} tensor_spec;

typedef float logit_table[GOLDEN_STEPS][GOLDEN_VOCAB];

static int g_failures = 0;
static size_t g_projections = 0; /* onto the vocabulary */

/* Linked with --wrap=lis_matvec. No other matrix has GOLDEN_VOCAB rows. */
void __real_lis_matvec(const lis_loaded_tensor *weight, const float *input,
                       size_t rows, size_t cols, float *out,
                       lis_thread_pool *pool);
void __wrap_lis_matvec(const lis_loaded_tensor *weight, const float *input,
                       size_t rows, size_t cols, float *out,
                       lis_thread_pool *pool);

void __wrap_lis_matvec(const lis_loaded_tensor *weight, const float *input,
                       size_t rows, size_t cols, float *out,
                       lis_thread_pool *pool)
{
    g_projections += rows == GOLDEN_VOCAB;
    __real_lis_matvec(weight, input, rows, cols, out, pool);
}

static void fail(const char *label, const char *message)
{
    fprintf(stderr, "%s: %s\n", label, message);
    ++g_failures;
}

/* Same formula as weight() in the generator. */
static float golden_weight(size_t kind, size_t layer, size_t index)
{
    const size_t seed = layer * 16U + kind;
    const size_t value = (index * index * 7U + index * (13U + 2U * seed) +
                          5U * seed + 3U) % 61U;

    if (kind == INPUT_NORM || kind == POST_NORM || kind == FINAL_NORM ||
        kind == Q_NORM || kind == K_NORM) {
        return (float)(value + 8U) / (float)GOLDEN_NORM_DIVISOR;
    }
    return ((float)value - 30.0f) /
           (float)(kind == EMBED ? GOLDEN_EMBED_DIVISOR
                                 : GOLDEN_WEIGHT_DIVISOR);
}

static size_t spec_count(const tensor_spec *spec)
{
    return spec->rows * (spec->cols == 0U ? 1U : spec->cols);
}

/* A tied model has no lm_head and projects with the embedding. */
static size_t fill_specs(const golden_model *m, int tied, tensor_spec *specs)
{
    const size_t q_width = m->heads * m->head_dim;
    const size_t kv_width = m->kv_heads * m->head_dim;
    const struct {
        const char *suffix;
        size_t kind;
        size_t rows;
        size_t cols;
    } layer_tensors[] = {
        { "input_layernorm", INPUT_NORM, m->hidden, 0 },
        { "self_attn.q_proj", Q, q_width, m->hidden },
        { "self_attn.k_proj", K, kv_width, m->hidden },
        { "self_attn.v_proj", V, kv_width, m->hidden },
        { "self_attn.o_proj", O, m->hidden, q_width },
        { "post_attention_layernorm", POST_NORM, m->hidden, 0 },
        { "mlp.gate_proj", GATE, m->intermediate, m->hidden },
        { "mlp.up_proj", UP, m->intermediate, m->hidden },
        { "mlp.down_proj", DOWN, m->hidden, m->intermediate },
        /* Qwen3 only; must stay last. */
        { "self_attn.q_norm", Q_NORM, m->head_dim, 0 },
        { "self_attn.k_norm", K_NORM, m->head_dim, 0 }
    };
    const size_t per_layer = ARRAY_LEN(layer_tensors) - (m->qwen3 ? 0U : 2U);
    size_t used = 0;
    size_t layer;
    size_t index;

    specs[used++] = (tensor_spec){ "model.embed_tokens.weight", EMBED, 0,
                                   GOLDEN_VOCAB, m->hidden };
    specs[used++] = (tensor_spec){ "model.norm.weight", FINAL_NORM, 0,
                                   m->hidden, 0 };
    if (!tied) {
        specs[used++] = (tensor_spec){ "lm_head.weight", LM_HEAD, 0,
                                       GOLDEN_VOCAB, m->hidden };
    }
    for (layer = 0; layer < m->layers; ++layer) {
        for (index = 0; index < per_layer; ++index) {
            tensor_spec *spec = &specs[used++];

            snprintf(spec->name, sizeof(spec->name),
                     "model.layers.%zu.%s.weight", layer,
                     layer_tensors[index].suffix);
            spec->kind = layer_tensors[index].kind;
            spec->layer = layer;
            spec->rows = layer_tensors[index].rows;
            spec->cols = layer_tensors[index].cols;
        }
    }
    return used;
}

/*
 * Every golden weight is zero or a normal number in all three dtypes and fits
 * them exactly, so dropping the low bits here loses nothing.
 */
static int write_value(FILE *fp, const char *dtype, float value)
{
    uint32_t bits;
    uint16_t half;

    memcpy(&bits, &value, sizeof(bits));
    if (strcmp(dtype, "F32") == 0) {
        return fwrite(&bits, sizeof(bits), 1, fp) == 1;
    }
    if (strcmp(dtype, "BF16") == 0) {
        half = (uint16_t)(bits >> 16);
    } else if (value == 0.0f) {
        half = 0;
    } else {
        half = (uint16_t)(((bits >> 16) & 0x8000U) |
                          ((((bits >> 23) & 0xffU) - 112U) << 10) |
                          ((bits >> 13) & 0x3ffU));
    }
    return fwrite(&half, sizeof(half), 1, fp) == 1;
}

static int write_weights(const char *path, const golden_model *m, int tied)
{
    static char header[8192];
    static tensor_spec specs[MAX_TENSORS];
    const size_t width = strcmp(m->dtype, "F32") == 0 ? 4U : 2U;
    const size_t count = fill_specs(m, tied, specs);
    unsigned char prefix[8];
    size_t used = 0;
    size_t offset = 0;
    size_t index;
    size_t element;
    int ok = 1;
    FILE *fp = NULL;

    for (index = 0; index < count; ++index) {
        const size_t bytes = spec_count(&specs[index]) * width;
        char shape[48];

        if (specs[index].cols == 0U) {
            snprintf(shape, sizeof(shape), "[%zu]", specs[index].rows);
        } else {
            snprintf(shape, sizeof(shape), "[%zu,%zu]", specs[index].rows,
                     specs[index].cols);
        }
        used += (size_t)snprintf(
            header + used, sizeof(header) - used,
            "%s\"%s\":{\"dtype\":\"%s\",\"shape\":%s,"
            "\"data_offsets\":[%zu,%zu]}",
            index == 0U ? "{" : ",", specs[index].name, m->dtype, shape, offset,
            offset + bytes);
        if (used + 2U > sizeof(header)) {
            return 0;
        }
        offset += bytes;
    }
    header[used++] = '}';
    for (index = 0; index < sizeof(prefix); ++index) {
        prefix[index] = (unsigned char)((uint64_t)used >> (8U * index));
    }

    fp = fopen(path, "wb");
    if (fp == NULL) {
        return 0;
    }
    ok = fwrite(prefix, sizeof(prefix), 1, fp) == 1 &&
         fwrite(header, used, 1, fp) == 1;
    for (index = 0; ok && index < count; ++index) {
        for (element = 0; ok && element < spec_count(&specs[index]);
             ++element) {
            ok = write_value(fp, m->dtype,
                             golden_weight(specs[index].kind,
                                           specs[index].layer, element));
        }
    }
    return fclose(fp) == 0 && ok;
}

/* A NULL eps leaves the field out. */
static int write_config(const char *path, const golden_model *m,
                        int tied, const char *eps)
{
    const char *torch_dtype = strcmp(m->dtype, "F32") == 0 ? "float32"
                              : strcmp(m->dtype, "F16") == 0 ? "float16"
                                                             : "bfloat16";
    FILE *fp = fopen(path, "wb");
    int ok;

    if (fp == NULL) {
        return 0;
    }
    ok = fprintf(fp,
                 "{%s\"num_hidden_layers\":%zu,"
                 "\"hidden_size\":%zu,\"intermediate_size\":%zu,"
                 "\"num_attention_heads\":%zu,\"num_key_value_heads\":%zu,"
                 "\"head_dim\":%zu,\"vocab_size\":%d,\"rope_theta\":10000.0,"
                 "%s%s%s%s\"torch_dtype\":\"%s\","
                 "\"max_position_embeddings\":%d}",
                 m->qwen3 ? "\"model_type\":\"qwen3\","
                            "\"architectures\":[\"Qwen3ForCausalLM\"],"
                            "\"attention_bias\":false,"
                            "\"use_sliding_window\":false,"
                            "\"hidden_act\":\"silu\","
                          : "\"model_type\":\"llama\",",
                 m->layers, m->hidden, m->intermediate, m->heads, m->kv_heads,
                 m->head_dim, GOLDEN_VOCAB,
                 eps == NULL ? "" : "\"rms_norm_eps\":",
                 eps == NULL ? "" : eps, eps == NULL ? "" : ",",
                 tied ? "\"tie_word_embeddings\":true," : "", torch_dtype,
                 GOLDEN_TOKENS) > 0;
    return fclose(fp) == 0 && ok;
}

static lis_status run_model(const golden_model *m, size_t threads,
                            logit_table logits)
{
    const lis_model_source source = lis_model_source_from_path(MODEL_DIR);
    const size_t prompt_length = GOLDEN_PROMPT;
    lis_loaded_model model = { 0 };
    lis_runtime_options options = { 0 };
    lis_runtime_context runtime = { 0 };
    size_t step;
    lis_status status = lis_loader_load(&source, &model);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_runtime_options_init(&options, &model.metadata,
                                      lis_backend_cpu_reference(), 1);
    if (status == LIS_STATUS_OK) {
        options.thread_count = threads;
        status = lis_runtime_init(&runtime, &options);
    }
    if (status == LIS_STATUS_OK) {
        status = (m->qwen3 ? lis_runtime_qwen3_prefill
                           : lis_runtime_llama_prefill)(
            &runtime, &model, m->tokens, &prompt_length, 1, logits[0],
            GOLDEN_VOCAB);
        for (step = 1; status == LIS_STATUS_OK && step < GOLDEN_STEPS;
             ++step) {
            status = (m->qwen3 ? lis_runtime_qwen3_decode
                               : lis_runtime_llama_decode)(
                &runtime, &model, m->tokens[GOLDEN_PROMPT + step - 1U],
                logits[step], GOLDEN_VOCAB);
        }
        if (lis_runtime_destroy(&runtime) != LIS_STATUS_OK) {
            status = LIS_STATUS_CLEANUP_FAILED;
        }
    }
    lis_loaded_model_destroy(&model);
    return status;
}

static int values_match(double actual, double expected)
{
    /* Written so that a NaN on either side does not match. */
    return fabs(actual - expected) <=
           1.0e-6 + 1.0e-4 * fmax(fabs(actual), fabs(expected));
}

/* Count the logits outside the tolerance; print them if a label is given. */
static size_t count_mismatches(const char *label, logit_table actual,
                               const golden_case *expected)
{
    size_t mismatches = 0;
    size_t step;
    size_t token;

    for (step = 0; step < GOLDEN_STEPS; ++step) {
        for (token = 0; token < GOLDEN_VOCAB; ++token) {
            const double value = (double)actual[step][token];
            const double wanted = expected->logits[step][token];

            if (values_match(value, wanted)) {
                continue;
            }
            if (label != NULL && mismatches == 0U) {
                fprintf(stderr,
                        "%s: first mismatch at step=%zu token=%zu "
                        "expected=%.9g actual=%.9g\n",
                        label, step, token, wanted, value);
            }
            ++mismatches;
        }
    }
    return mismatches;
}

static void check_case(const golden_case *expected, size_t threads)
{
    static logit_table logits;
    char label[96];
    size_t index;
    size_t mismatches;
    golden_case altered = *expected;
    lis_status status;

    memset(logits, 0, sizeof(logits));
    status = run_model(&golden_models[expected->model], threads, logits);
    snprintf(label, sizeof(label), "golden %s backend=%s threads=%zu",
             expected->name, lis_cpu_dispatch_backend_name(), threads);
    if (status != LIS_STATUS_OK) {
        fail(label, lis_status_name(status));
        return;
    }
    mismatches = count_mismatches(label, logits, expected);
    if (mismatches != 0U) {
        fprintf(stderr, "%s: %zu of %d logits differ\n", label, mismatches,
                GOLDEN_STEPS * GOLDEN_VOCAB);
        ++g_failures;
        return;
    }

    /* The comparison must notice one wrong value and every known fault. */
    altered.logits[GOLDEN_STEPS - 1][GOLDEN_VOCAB - 1] += 0.001;
    if (count_mismatches(NULL, logits, &altered) != 1U) {
        fail(label, "one altered expected value was not detected");
    }
    for (index = 0; index < ARRAY_LEN(golden_faults); ++index) {
        if (golden_faults[index].model == expected->model &&
            strcmp(golden_faults[index].eps, expected->eps) == 0 &&
            count_mismatches(NULL, logits, &golden_faults[index]) == 0U) {
            fail(label, golden_faults[index].name);
        }
    }
}

/* Leaving rms_norm_eps out must behave exactly like writing 1e-5. */
static void check_default_eps(void)
{
    const golden_model *m = &golden_models[0];
    static logit_table explicit_eps;
    static logit_table omitted_eps;

    if (!write_weights(MODEL_DIR "/model.safetensors", m, 0) ||
        !write_config(MODEL_DIR "/config.json", m, 0, "1e-5") ||
        run_model(m, 1, explicit_eps) != LIS_STATUS_OK ||
        !write_config(MODEL_DIR "/config.json", m, 0, NULL) ||
        run_model(m, 1, omitted_eps) != LIS_STATUS_OK) {
        fail("golden default eps", "model run failed");
    } else if (memcmp(explicit_eps, omitted_eps, sizeof(omitted_eps)) != 0) {
        fail("golden default eps", "omitted eps differs from 1e-5");
    }
}

/*
 * Feed all tokens, the first `prompt_length` of them as the prompt, and return
 * the final state. The runtime stays open so that the caller can compare it.
 */
static lis_status run_split(const golden_model *m,
                            const lis_loaded_model *model,
                            size_t prompt_length, lis_runtime_context *runtime,
                            float *logits)
{
    lis_runtime_options options = { 0 };
    size_t index;
    lis_status status = lis_runtime_options_init(
        &options, &model->metadata, lis_backend_cpu_reference(), 1);

    if (status == LIS_STATUS_OK) {
        status = lis_runtime_init(runtime, &options);
    }
    if (status != LIS_STATUS_OK) {
        return status;
    }
    g_projections = 0;
    status = (m->qwen3 ? lis_runtime_qwen3_prefill
                       : lis_runtime_llama_prefill)(
        runtime, model, m->tokens, &prompt_length, 1, logits, GOLDEN_VOCAB);
    if (g_projections != 1U) {
        fail("prompt split", "prefill must project onto the vocabulary once");
    }
    for (index = prompt_length;
         status == LIS_STATUS_OK && index < GOLDEN_TOKENS; ++index) {
        status = (m->qwen3 ? lis_runtime_qwen3_decode
                           : lis_runtime_llama_decode)(
            runtime, model, m->tokens[index], logits, GOLDEN_VOCAB);
    }
    if (g_projections != 1U + GOLDEN_TOKENS - prompt_length) {
        fail("prompt split", "every decode must project once");
    }
    return status;
}

/*
 * A prompt token must leave the same state as a decoded one, although only the
 * last prompt token gets logits. GOLDEN_TOKENS is also the context limit.
 */
static void check_prompt_split(const golden_model *m, int tied)
{
    const lis_model_source source = lis_model_source_from_path(MODEL_DIR);
    lis_loaded_model model = { 0 };
    lis_runtime_context all_decoded = { 0 };
    float expected[GOLDEN_VOCAB];
    size_t length;

    if (!write_weights(MODEL_DIR "/model.safetensors", m, tied) ||
        !write_config(MODEL_DIR "/config.json", m, tied, "1e-5") ||
        lis_loader_load(&source, &model) != LIS_STATUS_OK) {
        fail("prompt split", "could not load the model");
        return;
    }
    if (run_split(m, &model, 1, &all_decoded, expected) != LIS_STATUS_OK) {
        fail("prompt split", "run failed");
    }
    for (length = 2; length <= GOLDEN_TOKENS; ++length) {
        lis_runtime_context runtime = { 0 };
        float logits[GOLDEN_VOCAB];
        const size_t bytes = all_decoded.kv_cache.layout.bytes_per_cache;

        if (run_split(m, &model, length, &runtime, logits) != LIS_STATUS_OK) {
            fail("prompt split", "run failed");
        } else if (memcmp(logits, expected, sizeof(logits)) != 0 ||
                   runtime.batch.positions[0] !=
                       all_decoded.batch.positions[0] ||
                   memcmp(runtime.kv_cache.keys, all_decoded.kv_cache.keys,
                          bytes) != 0 ||
                   memcmp(runtime.kv_cache.values, all_decoded.kv_cache.values,
                          bytes) != 0) {
            fail("prompt split", "the state depends on the prompt length");
        }
        (void)lis_runtime_destroy(&runtime);
    }
    (void)lis_runtime_destroy(&all_decoded);
    lis_loaded_model_destroy(&model);
}

/* The min..inf statistics of one reported tensor, or NULL. */
static const lis_layer_trace_step *find_step(
    const lis_layer_trace_record *record, const char *name)
{
    size_t index;

    for (index = 0; index < record->step_count; ++index) {
        if (strcmp(record->steps[index].name, name) == 0) {
            return &record->steps[index];
        }
    }
    return NULL;
}

/*
 * Two runtimes with layer diagnostics take turns. Each must keep its own FP32
 * keys of layer 1. An F32 cache stores the same keys without loss, so the
 * scores recomputed from both sources must be equal.
 */
static void check_separate_layer1_keys(void)
{
    const golden_model *m = &golden_models[0];
    const lis_model_source source = lis_model_source_from_path(MODEL_DIR);
    const size_t prompt_length = GOLDEN_PROMPT;
    size_t prompts[2][GOLDEN_PROMPT];
    lis_loaded_model model = { 0 };
    lis_runtime_context runtimes[2];
    lis_layer_trace_record records[2];
    float logits[GOLDEN_VOCAB];
    size_t index;
    size_t run;

    memset(runtimes, 0, sizeof(runtimes));
    memset(records, 0, sizeof(records));
    for (index = 0; index < GOLDEN_PROMPT; ++index) {
        prompts[0][index] = m->tokens[index];
        prompts[1][index] = m->tokens[GOLDEN_PROMPT - 1U - index];
    }
    if (strcmp(m->dtype, "F32") != 0 ||
        !write_weights(MODEL_DIR "/model.safetensors", m, 0) ||
        !write_config(MODEL_DIR "/config.json", m, 0, "1e-5") ||
        lis_loader_load(&source, &model) != LIS_STATUS_OK) {
        fail("layer-1 keys", "could not load the F32 model");
        return;
    }
    for (run = 0; run < 2U; ++run) {
        lis_runtime_options options = { 0 };

        if (lis_layer_trace_record_init(
                &records[run], LIS_LAYER_TRACE_INITIAL_CAPACITY) !=
                LIS_STATUS_OK ||
            lis_layer_trace_record_configure_llama_layout(
                &records[run], 1, m->layers) != LIS_STATUS_OK ||
            lis_runtime_options_init(&options, &model.metadata,
                                     lis_backend_cpu_reference(), 1) !=
                LIS_STATUS_OK) {
            fail("layer-1 keys", "could not set up a run");
            break;
        }
        options.layer_checkpoints_enabled = 1;
        options.layer_checkpoints_target_step = 1;
        options.layer_trace_record = &records[run];
        if (lis_runtime_init(&runtimes[run], &options) != LIS_STATUS_OK ||
            lis_runtime_llama_prefill(&runtimes[run], &model, prompts[run],
                                      &prompt_length, 1, logits,
                                      GOLDEN_VOCAB) != LIS_STATUS_OK) {
            fail("layer-1 keys", "prefill failed");
        }
    }
    for (run = 0; run < 2U; ++run) {
        const lis_layer_trace_step *cached;
        const lis_layer_trace_step *kept;

        if (lis_runtime_llama_decode(&runtimes[run], &model,
                                     m->tokens[GOLDEN_PROMPT], logits,
                                     GOLDEN_VOCAB) != LIS_STATUS_OK) {
            fail("layer-1 keys", "decode failed");
        }
        cached = find_step(&records[run], "layer.1.attn_scores_head0_recon");
        kept = find_step(&records[run], "layer.1.attn_scores_head0_fp32k");
        if (cached == NULL || kept == NULL ||
            cached->shape[0] != GOLDEN_PROMPT + 1U ||
            kept->shape[0] != cached->shape[0] || kept->min != cached->min ||
            kept->max != cached->max || kept->mean != cached->mean ||
            kept->l2 != cached->l2) {
            fail("layer-1 keys", "a run used the keys of another run");
        }
    }
    for (run = 0; run < 2U; ++run) {
        if (lis_runtime_destroy(&runtimes[run]) != LIS_STATUS_OK) {
            fail("layer-1 keys", "cleanup failed");
        }
        lis_layer_trace_record_destroy(&records[run]);
    }
    lis_loaded_model_destroy(&model);
}

static int avx2_available(void)
{
    setenv("LIS_SIMD", "avx2", 1);
    lis_cpu_dispatch_init(lis_cpu_features_get());
    return strcmp(lis_cpu_dispatch_backend_name(), "avx2") == 0;
}

int main(void)
{
    static const size_t thread_counts[] = { 1, 3 };
    const char *backends[] = { "reference", "avx2" };
    const size_t backend_count = avx2_available() ? 2U : 1U;
    size_t backend;
    size_t index;
    size_t threads;

    if (mkdir(MODEL_DIR, 0755) != 0 && errno != EEXIST) {
        fail("golden", "could not create the model directory");
        return 1;
    }
    for (index = 0; index < ARRAY_LEN(golden_cases);
         ++index) {
        const golden_model *m = &golden_models[golden_cases[index].model];

        if (!write_weights(MODEL_DIR "/model.safetensors", m, 0) ||
            !write_config(MODEL_DIR "/config.json", m, 0,
                          golden_cases[index].eps)) {
            fail(golden_cases[index].name, "could not write the model");
            break;
        }
        for (backend = 0; backend < backend_count; ++backend) {
            setenv("LIS_SIMD", backends[backend], 1);
            for (threads = 0; threads < ARRAY_LEN(thread_counts); ++threads) {
                check_case(&golden_cases[index], thread_counts[threads]);
            }
        }
    }
    check_default_eps();
    for (index = 0; index < ARRAY_LEN(golden_models); ++index) {
        check_prompt_split(&golden_models[index], 0);
        check_prompt_split(&golden_models[index], 1);
    }
    check_separate_layer1_keys();
    remove(MODEL_DIR "/model.safetensors");
    remove(MODEL_DIR "/config.json");
    rmdir(MODEL_DIR);

    if (g_failures != 0) {
        fprintf(stderr, "%d golden test failure(s)\n", g_failures);
        return 1;
    }
    printf("golden tests passed (%zu backend(s))\n", backend_count);
    return 0;
}
