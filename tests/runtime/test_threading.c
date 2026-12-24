#define _POSIX_C_SOURCE 200809L

#include "lis/backend.h"
#include "lis/runtime.h"
#include "lis/thread_pool.h"
#include "lis/status.h"

#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_failures;

static void expect_status(const char *name, lis_status actual,
                          lis_status expected)
{
    if (actual != expected) {
        fprintf(stderr, "%s: expected %s, got %s\n", name,
                lis_status_name(expected), lis_status_name(actual));
        ++g_failures;
    }
}

static void expect_size(const char *name, size_t actual, size_t expected)
{
    if (actual != expected) {
        fprintf(stderr, "%s: expected %zu, got %zu\n", name, expected,
                actual);
        ++g_failures;
    }
}

static void expect_float(const char *name, float actual, float expected)
{
    if (actual != expected) {
        fprintf(stderr, "%s: expected %g, got %g\n", name,
                (double)expected, (double)actual);
        ++g_failures;
    }
}

/* --- Thread pool lifecycle and dispatch --- */

/* Only the parent of the worker threads calls these functions. Each fault
 * case runs in a fresh process, before the regular multithreaded tests. */
enum fault_site { NONE, ALLOC, MUTEX, COND, CREATE, JOIN };
static struct {
    enum fault_site site;
    size_t nth, calls;
    size_t mutexes, conds, starts, joins;
    pthread_t unjoined;
} fault;

static int fail_here(enum fault_site site)
{
    return fault.site == site && ++fault.calls == fault.nth;
}

void *__real_calloc(size_t count, size_t size);
int __real_pthread_mutex_init(pthread_mutex_t *, const pthread_mutexattr_t *);
int __real_pthread_mutex_destroy(pthread_mutex_t *);
int __real_pthread_cond_init(pthread_cond_t *, const pthread_condattr_t *);
int __real_pthread_cond_destroy(pthread_cond_t *);
int __real_pthread_create(pthread_t *, const pthread_attr_t *,
                          void *(*fn)(void *), void *);
int __real_pthread_join(pthread_t thread, void **result);

void *__wrap_calloc(size_t count, size_t size)
{
    return fail_here(ALLOC) ? NULL : __real_calloc(count, size);
}

int __wrap_pthread_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr)
{
    int rc = fail_here(MUTEX) ? ENOMEM : __real_pthread_mutex_init(mutex, attr);
    if (rc == 0) ++fault.mutexes;
    return rc;
}

int __wrap_pthread_mutex_destroy(pthread_mutex_t *mutex)
{
    int rc = __real_pthread_mutex_destroy(mutex);
    if (rc == 0) --fault.mutexes;
    return rc;
}

int __wrap_pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr)
{
    int rc = fail_here(COND) ? ENOMEM : __real_pthread_cond_init(cond, attr);
    if (rc == 0) ++fault.conds;
    return rc;
}

int __wrap_pthread_cond_destroy(pthread_cond_t *cond)
{
    int rc = __real_pthread_cond_destroy(cond);
    if (rc == 0) --fault.conds;
    return rc;
}

int __wrap_pthread_create(pthread_t *id, const pthread_attr_t *attr,
                          void *(*fn)(void *), void *arg)
{
    int rc = fail_here(CREATE) ? EAGAIN : __real_pthread_create(id, attr, fn, arg);
    if (rc == 0) ++fault.starts;
    return rc;
}

int __wrap_pthread_join(pthread_t thread, void **result)
{
    int rc;

    if (fail_here(JOIN)) {
        fault.unjoined = thread;
        return EINVAL;
    }
    rc = __real_pthread_join(thread, result);
    if (rc == 0) ++fault.joins;
    return rc;
}

static void test_pool_init_destroy_single(void)
{
    lis_thread_pool *pool = NULL;

    expect_status("pool init single", lis_thread_pool_init(&pool, 1),
                  LIS_STATUS_OK);
    expect_size("pool thread count single", lis_thread_pool_thread_count(pool),
                1);
    lis_thread_pool_destroy(&pool);
    if (pool != NULL) {
        fprintf(stderr, "pool destroy did not set pointer to NULL\n");
        ++g_failures;
    }
}

static void test_pool_init_destroy_multi(void)
{
    lis_thread_pool *pool = NULL;

    expect_status("pool init multi", lis_thread_pool_init(&pool, 4),
                  LIS_STATUS_OK);
    expect_size("pool thread count multi", lis_thread_pool_thread_count(pool),
                4);
    lis_thread_pool_destroy(&pool);
    if (pool != NULL) {
        fprintf(stderr, "pool destroy multi did not set pointer to NULL\n");
        ++g_failures;
    }
}

static void test_pool_init_zero_rejected(void)
{
    lis_thread_pool *pool = NULL;

    expect_status("pool init zero", lis_thread_pool_init(&pool, 0),
                  LIS_STATUS_INVALID_ARGUMENT);
}

static void test_pool_null_safety(void)
{
    expect_status("pool init null out", lis_thread_pool_init(NULL, 1),
                  LIS_STATUS_INVALID_ARGUMENT);
    lis_thread_pool_destroy(NULL);
    expect_size("pool thread count null", lis_thread_pool_thread_count(NULL),
                0);
}

static void test_pool_double_destroy(void)
{
    lis_thread_pool *pool = NULL;

    expect_status("pool init for double destroy",
                  lis_thread_pool_init(&pool, 2), LIS_STATUS_OK);
    lis_thread_pool_destroy(&pool);
    lis_thread_pool_destroy(&pool);
}

typedef struct {
    float *values;
} add_one_ctx;

static void add_one_work(size_t start, size_t count, void *context)
{
    add_one_ctx *ctx = (add_one_ctx *)context;
    size_t i;

    for (i = start; i < start + count; ++i) {
        ctx->values[i] += 1.0f;
    }
}

static void test_pool_dispatch_single_thread(void)
{
    lis_thread_pool *pool = NULL;
    float values[8] = { 0 };
    add_one_ctx ctx = { .values = values };
    size_t i;

    expect_status("pool init for dispatch single",
                  lis_thread_pool_init(&pool, 1), LIS_STATUS_OK);
    expect_status("dispatch single",
                  lis_thread_pool_dispatch(pool, 8, add_one_work, &ctx),
                  LIS_STATUS_OK);
    for (i = 0; i < 8; ++i) {
        expect_float("dispatch single value", values[i], 1.0f);
    }
    lis_thread_pool_destroy(&pool);
}

static void test_pool_dispatch_multi_thread(void)
{
    lis_thread_pool *pool = NULL;
    float values[100] = { 0 };
    add_one_ctx ctx = { .values = values };
    size_t i;

    expect_status("pool init for dispatch multi",
                  lis_thread_pool_init(&pool, 4), LIS_STATUS_OK);
    expect_status("dispatch multi",
                  lis_thread_pool_dispatch(pool, 100, add_one_work, &ctx),
                  LIS_STATUS_OK);
    for (i = 0; i < 100; ++i) {
        expect_float("dispatch multi value", values[i], 1.0f);
    }
    lis_thread_pool_destroy(&pool);
}

static void test_pool_dispatch_total_less_than_threads(void)
{
    lis_thread_pool *pool = NULL;
    float values[3] = { 0 };
    add_one_ctx ctx = { .values = values };
    size_t i;

    expect_status("pool init total<threads",
                  lis_thread_pool_init(&pool, 8), LIS_STATUS_OK);
    expect_status("dispatch total<threads",
                  lis_thread_pool_dispatch(pool, 3, add_one_work, &ctx),
                  LIS_STATUS_OK);
    for (i = 0; i < 3; ++i) {
        expect_float("total<threads value", values[i], 1.0f);
    }
    lis_thread_pool_destroy(&pool);
}

static void test_pool_dispatch_zero_total(void)
{
    lis_thread_pool *pool = NULL;

    expect_status("pool init for zero total",
                  lis_thread_pool_init(&pool, 2), LIS_STATUS_OK);
    expect_status("dispatch zero total",
                  lis_thread_pool_dispatch(pool, 0, add_one_work, NULL),
                  LIS_STATUS_OK);
    lis_thread_pool_destroy(&pool);
}

static void test_pool_dispatch_multiple_rounds(void)
{
    lis_thread_pool *pool = NULL;
    float values[16] = { 0 };
    add_one_ctx ctx = { .values = values };
    int round;
    size_t i;

    expect_status("pool init for multi-round",
                  lis_thread_pool_init(&pool, 3), LIS_STATUS_OK);
    for (round = 0; round < 5; ++round) {
        expect_status("dispatch round",
                      lis_thread_pool_dispatch(pool, 16, add_one_work, &ctx),
                      LIS_STATUS_OK);
    }
    for (i = 0; i < 16; ++i) {
        expect_float("multi-round value", values[i], 5.0f);
    }
    lis_thread_pool_destroy(&pool);
}

static void test_pool_dispatch_boundaries(void)
{
    const size_t totals[] = { 0, 1, 2, 3, 4, 9 };
    size_t threads;

    for (threads = 1; threads <= 4; threads *= 2) {
        lis_thread_pool *pool = NULL;
        size_t i;

        expect_status("boundary pool", lis_thread_pool_init(&pool, threads),
                      LIS_STATUS_OK);
        for (i = 0; i < sizeof(totals) / sizeof(totals[0]); ++i) {
            float values[10] = { 0 };
            add_one_ctx ctx = { .values = values };
            size_t j;

            expect_status("boundary dispatch",
                          lis_thread_pool_dispatch(pool, totals[i], add_one_work,
                                                   &ctx), LIS_STATUS_OK);
            for (j = 0; j < sizeof(values) / sizeof(values[0]); ++j) {
                expect_float("visited exactly once", values[j],
                             j < totals[i] ? 1.0f : 0.0f);
            }
        }
        expect_status("boundary shutdown", lis_thread_pool_destroy(&pool),
                      LIS_STATUS_OK);
    }
}

/* --- Runtime thread pool integration --- */

static lis_model_metadata valid_metadata(void)
{
    lis_model_config config = {
        .family = LIS_MODEL_FAMILY_LLAMA3_DECODER,
        .layer_count = 1,
        .hidden_size = 1,
        .intermediate_size = 1,
        .attention_head_count = 1,
        .kv_head_count = 1,
        .head_dim = 1,
        .vocab_size = 3,
        .rope_theta = 10000.0f,
        .rms_norm_eps = 1.0e-5f,
        .weight_dtype = LIS_DTYPE_F32,
        .context = lis_context_window_policy_default(8, 4),
    };
    lis_model_metadata metadata = {
        .config = config,
        .support = lis_model_support_envelope_default(),
    };

    return metadata;
}

static void test_runtime_init_thread_count_default(void)
{
    lis_model_metadata metadata = valid_metadata();
    lis_runtime_options options = { 0 };
    lis_runtime_context runtime = { 0 };

    expect_status("runtime options default threads",
                  lis_runtime_options_init(&options, &metadata,
                                           lis_backend_cpu_reference(), 1),
                  LIS_STATUS_OK);
    expect_size("default thread count", options.thread_count, 1);
    expect_status("runtime init default threads",
                  lis_runtime_init(&runtime, &options), LIS_STATUS_OK);
    expect_size("runtime pool threads",
                lis_thread_pool_thread_count(runtime.pool), 1);
    lis_runtime_destroy(&runtime);
}

static void check_startup_failure(enum fault_site site, size_t nth,
                                  size_t started, lis_status expected)
{
    lis_thread_pool *pool = NULL;
    lis_model_metadata metadata = valid_metadata();
    lis_runtime_context runtime = { 0 };
    lis_runtime_options options = { 0 };

    fault.site = site;
    fault.nth = nth;
    if (site == JOIN) {
        expect_status("setup for failed join", lis_thread_pool_init(&runtime.pool, 4),
                      LIS_STATUS_OK);
        expect_status("join failure propagated", lis_runtime_destroy(&runtime),
                      expected);
        expect_size("other workers joined", fault.joins, started - 1);
        expect_size("unjoined mutex retained", fault.mutexes, 1);
        expect_size("unjoined conditions retained", fault.conds, 2);
        if (fault.calls >= nth) {
            expect_size("test reaped unjoined worker",
                        __real_pthread_join(fault.unjoined, NULL), 0);
        }
        /* The pool's worker array must remain live on an unconfirmed join.
         * The only safe production response is to stop the process. */
        _exit(g_failures ? 1 : 0);
    }
    expect_status("failed pool init", lis_thread_pool_init(&pool, 4), expected);
    expect_size("no partial pool", pool != NULL, 0);
    expect_size("worker starts", fault.starts, started);
    expect_size("worker joins", fault.joins, started);
    expect_size("mutex balance", fault.mutexes, 0);
    expect_size("cond balance", fault.conds, 0);

    if (site == CREATE && nth == 2) {
        expect_status("runtime options",
                      lis_runtime_options_init(&options, &metadata,
                                               lis_backend_cpu_reference(), 1),
                      LIS_STATUS_OK);
        options.thread_count = 4;
        fault.calls = 0;
        expect_status("runtime startup failure", lis_runtime_init(&runtime, &options),
                      LIS_STATUS_BAD_STATE);
        expect_size("runtime not published", runtime.pool != NULL ||
                    runtime.batch.positions != NULL || runtime.kv_cache.keys != NULL ||
                    runtime.kv_cache.values != NULL || runtime.phase != 0, 0);
        expect_size("runtime worker balance", fault.joins, fault.starts);
    }
    fault.site = NONE;
    test_pool_dispatch_multiple_rounds();
    expect_size("workers after recovery", fault.joins, fault.starts);
    expect_size("mutexes after recovery", fault.mutexes, 0);
    expect_size("conditions after recovery", fault.conds, 0);
}

static void test_startup_failures(void)
{
    static const struct {
        enum fault_site site;
        size_t nth, started;
        lis_status expected;
    } cases[] = {
        { ALLOC, 1, 0, LIS_STATUS_NO_MEMORY },
        { ALLOC, 2, 0, LIS_STATUS_NO_MEMORY },
        { MUTEX, 2, 1, LIS_STATUS_NO_MEMORY },
        { COND, 3, 1, LIS_STATUS_NO_MEMORY },
        { COND, 4, 1, LIS_STATUS_NO_MEMORY },
        { CREATE, 1, 0, LIS_STATUS_BAD_STATE },
        { CREATE, 2, 1, LIS_STATUS_BAD_STATE },
        { CREATE, 4, 3, LIS_STATUS_BAD_STATE },
        { JOIN, 2, 4, LIS_STATUS_CLEANUP_FAILED }
    };
    lis_thread_pool *pool = NULL;
    size_t i;

    expect_status("worker allocation overflow", lis_thread_pool_init(&pool, SIZE_MAX),
                  LIS_STATUS_OVERFLOW);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        pid_t pid = fork();
        int status;

        if (pid == 0) {
            g_failures = 0;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
            alarm(10);
#else
            alarm(2);
#endif
            check_startup_failure(cases[i].site, cases[i].nth,
                                  cases[i].started, cases[i].expected);
            alarm(0);
            exit(g_failures ? 1 : 0);
        }
        if (pid < 0 || waitpid(pid, &status, 0) != pid ||
            !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "startup failure case %zu failed or timed out\n", i);
            ++g_failures;
        }
    }
}

static void test_runtime_init_thread_count_multi(void)
{
    lis_model_metadata metadata = valid_metadata();
    lis_runtime_options options = { 0 };
    lis_runtime_context runtime = { 0 };

    expect_status("runtime options for multi-thread",
                  lis_runtime_options_init(&options, &metadata,
                                           lis_backend_cpu_reference(), 1),
                  LIS_STATUS_OK);
    options.thread_count = 4;
    expect_status("runtime init multi-thread",
                  lis_runtime_init(&runtime, &options), LIS_STATUS_OK);
    expect_size("runtime pool multi-threads",
                lis_thread_pool_thread_count(runtime.pool), 4);
    lis_runtime_destroy(&runtime);
}

static void test_runtime_init_thread_count_zero_rejected(void)
{
    lis_model_metadata metadata = valid_metadata();
    lis_runtime_options options = { 0 };
    lis_runtime_context runtime = { 0 };

    expect_status("runtime options for zero-thread",
                  lis_runtime_options_init(&options, &metadata,
                                           lis_backend_cpu_reference(), 1),
                  LIS_STATUS_OK);
    options.thread_count = 0;
    expect_status("runtime init zero threads",
                  lis_runtime_init(&runtime, &options),
                  LIS_STATUS_INVALID_ARGUMENT);
}

/* --- Llama forward with threading --- */

static char *copy_name(const char *name)
{
    char *copy = malloc(strlen(name) + 1U);

    if (copy != NULL) {
        strcpy(copy, name);
    }
    return copy;
}

static lis_status set_test_tensor(lis_loaded_tensor *tensor, const char *name,
                                  const float *data, size_t rank,
                                  const size_t *dims)
{
    lis_status status;

    tensor->name = copy_name(name);
    if (tensor->name == NULL) {
        return LIS_STATUS_NO_MEMORY;
    }
    status = lis_tensor_shape_make(rank, dims, &tensor->view.shape);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    tensor->view.dtype = LIS_DTYPE_F32;
    tensor->view.data = data;
    status = lis_tensor_shape_byte_size(&tensor->view.shape, tensor->view.dtype,
                                        &tensor->view.byte_len);
    return status;
}

static lis_status build_tiny_llama_model(lis_loaded_model *model,
                                          lis_model_metadata *metadata)
{
    lis_model_config config = {
        .family = LIS_MODEL_FAMILY_LLAMA3_DECODER,
        .layer_count = 1,
        .hidden_size = 1,
        .intermediate_size = 1,
        .attention_head_count = 1,
        .kv_head_count = 1,
        .head_dim = 1,
        .vocab_size = 3,
        .rope_theta = 10000.0f,
        .rms_norm_eps = 1.0e-5f,
        .weight_dtype = LIS_DTYPE_F32,
        .context = lis_context_window_policy_default(8, 4),
    };
    static const float embed[] = { 1.0f, 2.0f, 3.0f };
    static const float zero[] = { 0.0f };
    static const float one[] = { 1.0f };
    static const float head[] = { 0.1f, 0.2f, 0.9f };
    static const size_t embed_dims[] = { 3, 1 };
    static const size_t hidden_dims[] = { 1, 1 };
    static const size_t norm_dims[] = { 1 };
    static const size_t head_dims[] = { 3, 1 };

    *metadata = (lis_model_metadata){
        .config = config,
        .support = lis_model_support_envelope_default(),
    };

    memset(model, 0, sizeof(*model));
    model->format = LIS_MODEL_FORMAT_HUGGINGFACE_LOCAL;
    model->has_metadata = 1;
    model->metadata = *metadata;
    model->tensor_count = 12;
    model->tensors = calloc(model->tensor_count, sizeof(*model->tensors));
    if (model->tensors == NULL) {
        return LIS_STATUS_NO_MEMORY;
    }

    if (set_test_tensor(&model->tensors[0], "lis.token_embeddings.weight",
                        embed, 2, embed_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[1],
                        "lis.layer.0.attention_norm.weight", one, 1,
                        norm_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[2], "lis.layer.0.q_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[3], "lis.layer.0.k_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[4], "lis.layer.0.v_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[5], "lis.layer.0.o_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[6],
                        "lis.layer.0.mlp_norm.weight", one, 1,
                        norm_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[7], "lis.layer.0.gate_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[8], "lis.layer.0.up_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[9], "lis.layer.0.down_proj.weight",
                        zero, 2, hidden_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[10], "lis.output_norm.weight",
                        one, 1, norm_dims) != LIS_STATUS_OK ||
        set_test_tensor(&model->tensors[11], "lis.lm_head.weight",
                        head, 2, head_dims) != LIS_STATUS_OK) {
        lis_loaded_model_destroy(model);
        return LIS_STATUS_NO_MEMORY;
    }
    return LIS_STATUS_OK;
}

static void run_llama_tiny_fixture(size_t thread_count,
                                    float *logits_prefill,
                                    float *logits_decode,
                                    size_t *prefill_token,
                                    size_t *decode_token)
{
    lis_loaded_model model = { 0 };
    lis_model_metadata metadata = { 0 };
    lis_runtime_options options = { 0 };
    lis_runtime_context runtime = { 0 };
    const size_t tokens[] = { 0, 1 };
    const size_t lengths[] = { 2 };
    float logits[3] = { 0 };

    if (build_tiny_llama_model(&model, &metadata) != LIS_STATUS_OK) {
        fprintf(stderr, "failed to build tiny llama model\n");
        ++g_failures;
        return;
    }
    if (lis_runtime_options_init(&options, &metadata,
                                  lis_backend_cpu_reference(), 1) !=
        LIS_STATUS_OK) {
        fprintf(stderr, "runtime options init failed\n");
        ++g_failures;
        lis_loaded_model_destroy(&model);
        return;
    }
    options.thread_count = thread_count;
    if (lis_runtime_init(&runtime, &options) != LIS_STATUS_OK) {
        fprintf(stderr, "runtime init failed for thread_count=%zu\n",
                thread_count);
        ++g_failures;
        lis_loaded_model_destroy(&model);
        return;
    }
    if (lis_runtime_llama_prefill(&runtime, &model, tokens, lengths, 1,
                                   logits, 3) != LIS_STATUS_OK) {
        fprintf(stderr, "prefill failed for thread_count=%zu\n", thread_count);
        ++g_failures;
        lis_runtime_destroy(&runtime);
        lis_loaded_model_destroy(&model);
        return;
    }
    memcpy(logits_prefill, logits, sizeof(logits));
    lis_runtime_greedy_select(logits, 3, prefill_token);

    if (lis_runtime_llama_decode(&runtime, &model, *prefill_token, logits,
                                  3) != LIS_STATUS_OK) {
        fprintf(stderr, "decode failed for thread_count=%zu\n", thread_count);
        ++g_failures;
        lis_runtime_destroy(&runtime);
        lis_loaded_model_destroy(&model);
        return;
    }
    memcpy(logits_decode, logits, sizeof(logits));
    lis_runtime_greedy_select(logits, 3, decode_token);

    lis_runtime_destroy(&runtime);
    lis_loaded_model_destroy(&model);
}

static void test_llama_forward_threads_1_identity(void)
{
    float logits_prefill_1[3] = { 0 };
    float logits_decode_1[3] = { 0 };
    size_t prefill_token_1 = 0;
    size_t decode_token_1 = 0;

    run_llama_tiny_fixture(1, logits_prefill_1, logits_decode_1,
                            &prefill_token_1, &decode_token_1);
    expect_size("threads-1 prefill token", prefill_token_1, 2);
    expect_size("threads-1 decode token", decode_token_1, 2);
}

static void test_llama_forward_threads_2_identical(void)
{
    float logits_prefill_1[3] = { 0 };
    float logits_decode_1[3] = { 0 };
    float logits_prefill_2[3] = { 0 };
    float logits_decode_2[3] = { 0 };
    size_t pt1 = 0, dt1 = 0, pt2 = 0, dt2 = 0;
    size_t i;

    run_llama_tiny_fixture(1, logits_prefill_1, logits_decode_1, &pt1, &dt1);
    run_llama_tiny_fixture(2, logits_prefill_2, logits_decode_2, &pt2, &dt2);

    expect_size("threads-2 prefill token matches", pt2, pt1);
    expect_size("threads-2 decode token matches", dt2, dt1);
    for (i = 0; i < 3; ++i) {
        expect_float("threads-2 prefill logit", logits_prefill_2[i],
                     logits_prefill_1[i]);
        expect_float("threads-2 decode logit", logits_decode_2[i],
                     logits_decode_1[i]);
    }
}

static void test_llama_forward_threads_4_identical(void)
{
    float logits_prefill_1[3] = { 0 };
    float logits_decode_1[3] = { 0 };
    float logits_prefill_4[3] = { 0 };
    float logits_decode_4[3] = { 0 };
    size_t pt1 = 0, dt1 = 0, pt4 = 0, dt4 = 0;
    size_t i;

    run_llama_tiny_fixture(1, logits_prefill_1, logits_decode_1, &pt1, &dt1);
    run_llama_tiny_fixture(4, logits_prefill_4, logits_decode_4, &pt4, &dt4);

    expect_size("threads-4 prefill token matches", pt4, pt1);
    expect_size("threads-4 decode token matches", dt4, dt1);
    for (i = 0; i < 3; ++i) {
        expect_float("threads-4 prefill logit", logits_prefill_4[i],
                     logits_prefill_1[i]);
        expect_float("threads-4 decode logit", logits_decode_4[i],
                     logits_decode_1[i]);
    }
}

int main(void)
{
    test_startup_failures();
    /* Thread pool lifecycle and dispatch */
    test_pool_init_destroy_single();
    test_pool_init_destroy_multi();
    test_pool_init_zero_rejected();
    test_pool_null_safety();
    test_pool_double_destroy();
    test_pool_dispatch_single_thread();
    test_pool_dispatch_multi_thread();
    test_pool_dispatch_total_less_than_threads();
    test_pool_dispatch_zero_total();
    test_pool_dispatch_multiple_rounds();
    test_pool_dispatch_boundaries();

    /* Runtime thread pool integration */
    test_runtime_init_thread_count_default();
    test_runtime_init_thread_count_multi();
    test_runtime_init_thread_count_zero_rejected();

    /* Parallel forward path correctness */
    test_llama_forward_threads_1_identity();
    test_llama_forward_threads_2_identical();
    test_llama_forward_threads_4_identical();

    if (g_failures != 0) {
        fprintf(stderr, "%d threading test failure(s)\n", g_failures);
        return 1;
    }

    printf("threading tests passed\n");
    return 0;
}
