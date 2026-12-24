/*
 * Tests of driver.c functions that no public header exposes. The file includes
 * driver.c, so the binary is linked without driver.o.
 */
#define _POSIX_C_SOURCE 200809L

#include "../../srcs/cli/driver.c"

#define DIR_PATH "srcs/libs/test_driver_identity"
#define MODEL_FILE DIR_PATH "/model.safetensors"
#define CONFIG_FILE DIR_PATH "/config.json"
#define INPUT_FILE DIR_PATH "/tokens.txt"

static int g_failures = 0;

/* Linked with --wrap, so every call goes through these. */
void *__real_calloc(size_t count, size_t size);
void *__wrap_calloc(size_t count, size_t size);
FILE *__real_fopen(const char *path, const char *mode);
FILE *__wrap_fopen(const char *path, const char *mode);

static int g_fail_calloc = 0;
static size_t g_calloc_bytes = 0; /* of the last call */
static size_t g_model_opens = 0;
/* Called around the opening of the model file, when not NULL. */
static void (*g_before_model_open)(void) = NULL;
static void (*g_after_model_open)(void) = NULL;

void *__wrap_calloc(size_t count, size_t size)
{
    g_calloc_bytes = count * size;
    return g_fail_calloc ? NULL : __real_calloc(count, size);
}

FILE *__wrap_fopen(const char *path, const char *mode)
{
    const int is_model =
        strcmp(path, MODEL_FILE) == 0 && strcmp(mode, "rb") == 0;
    FILE *fp;

    g_model_opens += is_model;
    if (is_model && g_before_model_open != NULL) {
        g_before_model_open();
    }
    fp = __real_fopen(path, mode);
    if (is_model && g_after_model_open != NULL) {
        g_after_model_open();
    }
    return fp;
}

static void check(const char *label, int ok)
{
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", label);
        ++g_failures;
    }
}

/* ===== Token selection against a direct implementation ===== */

enum { MAX_VOCAB = 130, MAX_HISTORY = 40 };

typedef struct {
    size_t id;
    float raw;
    float adjusted;
    int suppressed;
    int penalized;
} ref_score;

static int ref_order(const void *lhs, const void *rhs)
{
    const ref_score *a = lhs;
    const ref_score *b = rhs;

    if (a->adjusted != b->adjusted) {
        return a->adjusted > b->adjusted ? -1 : 1;
    }
    return a->id < b->id ? -1 : a->id > b->id;
}

/* Search the history itself, as the driver did before it used a bit set. */
static void ref_scores(const lis_cli_selection_policy *policy,
                         const float *logits, size_t vocab,
                         const lis_tokenizer *tok, const size_t *history,
                         size_t history_count, ref_score *out)
{
    size_t id;
    size_t index;

    for (id = 0; id < vocab; ++id) {
        ref_score *score = &out[id];

        memset(score, 0, sizeof(*score));
        score->id = id;
        score->raw = logits[id];
        score->suppressed = lis_cli_token_is_suppressed_control(policy, tok,
                                                                id);
        for (index = 0; index < history_count; ++index) {
            score->penalized |= history[index] == id;
        }
        score->penalized = score->penalized &&
                           policy->repetition_penalty != 1.0f;
        score->adjusted = score->raw;
        if (score->penalized && score->raw != 0.0f) {
            score->adjusted = score->raw > 0.0f
                ? score->raw / policy->repetition_penalty
                : score->raw * policy->repetition_penalty;
        }
    }
}

static int selection_matches(const lis_cli_selection_policy *policy,
                             const float *logits, size_t vocab,
                             const lis_model_config *config,
                             const lis_tokenizer *tok, const size_t *history,
                             size_t history_count,
                             const lis_cli_token_set *set)
{
    ref_score all[MAX_VOCAB];
    ref_score kept[MAX_VOCAB];
    ref_score ranked[MAX_VOCAB];
    lis_cli_selection_diagnostics selection;
    lis_cli_topk_result topk = { 0 };
    float suppressed_best = -INFINITY;
    size_t kept_count = 0;
    size_t suppressed = 0;
    size_t penalized = 0;
    size_t raw_best = 0;
    size_t token = 0;
    size_t index;
    int stop = 0;
    int ok;

    ref_scores(policy, logits, vocab, tok, history, history_count, all);
    for (index = 0; index < vocab; ++index) {
        ranked[index] = all[index];
        if (all[index].suppressed) {
            ++suppressed;
            if (all[index].adjusted > suppressed_best) {
                suppressed_best = all[index].adjusted;
            }
            ranked[index].adjusted = -INFINITY;
            continue;
        }
        if (kept_count == 0 || logits[index] > logits[raw_best]) {
            raw_best = index;
        }
        penalized += all[index].penalized != 0;
        kept[kept_count++] = all[index];
    }
    if (lis_cli_select_generation_token(policy, logits, vocab, config, tok,
                                        set, &token, &stop, &selection) !=
        LIS_STATUS_OK) {
        return 0;
    }
    if (kept_count == 0) {
        return token == 0 && stop == 1;
    }
    qsort(kept, kept_count, sizeof(kept[0]), ref_order);
    ok = token == kept[0].id &&
         stop == (tok != NULL &&
                  lis_cli_token_is_structural_stop(config, tok, token)) &&
         selection.raw_score_selected == kept[0].raw &&
         selection.adjusted_score_selected == kept[0].adjusted &&
         selection.selected_token_penalized == kept[0].penalized &&
         selection.suppressed_token_count == suppressed &&
         selection.penalized_token_count == penalized &&
         selection.repetition_penalty_changed_selection ==
             (raw_best != token) &&
         selection.structural_suppression_affected ==
             (suppressed > 0 && suppressed_best > kept[0].adjusted) &&
         selection.runner_up_available == (kept_count > 1);
    if (ok && kept_count > 1) {
        ok = selection.runner_up_token_id == kept[1].id &&
             selection.runner_up_adjusted_score == kept[1].adjusted &&
             selection.decision_margin ==
                 kept[0].adjusted - kept[1].adjusted;
    }
    lis_cli_extract_topk_candidates(policy, logits, vocab, tok, set, token,
                                    &topk);
    qsort(ranked, vocab, sizeof(ranked[0]), ref_order);
    ok = ok && topk.count == (vocab < LIS_CLI_TOPK_CANDIDATE_COUNT
                                  ? vocab : LIS_CLI_TOPK_CANDIDATE_COUNT);
    for (index = 0; ok && index < topk.count; ++index) {
        ok = topk.entries[index].token_id == ranked[index].id &&
             topk.entries[index].raw_score == ranked[index].raw &&
             topk.entries[index].adjusted_score == ranked[index].adjusted &&
             topk.entries[index].is_selected == (ranked[index].id == token);
    }
    return ok;
}

static uint32_t next_random(uint32_t *state)
{
    *state = *state * 1664525U + 1013904223U;
    return *state >> 8;
}

static void test_selection_matches_reference(void)
{
    static const size_t vocabs[] = { 1, 2, 7, 8, 9, 63, 64, 65, MAX_VOCAB };
    static const char *const controls[] = {
        "<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>",
        "<|reserved_special_token_7|>"
    };
    char *token_bytes[MAX_VOCAB] = { 0 };
    size_t token_lens[MAX_VOCAB] = { 0 };
    uint32_t random = 7U;
    size_t round;
    size_t cases = 0;

    for (round = 0; round < 6000U; ++round) {
        const size_t vocab =
            vocabs[round % (sizeof(vocabs) / sizeof(vocabs[0]))];
        const lis_cli_selection_policy *policy =
            &LIS_CLI_SELECTION_POLICIES[next_random(&random) % 2U];
        /* Few distinct values, so ties are common. */
        const uint32_t levels = 2U + next_random(&random) % 12U;
        size_t history_count = next_random(&random) % (MAX_HISTORY + 1U);
        float logits[MAX_VOCAB];
        size_t history[MAX_HISTORY];
        lis_model_config config = { 0 };
        lis_tokenizer tok = { 0 };
        lis_cli_token_set set;
        size_t index;

        config.vocab_size = vocab;
        config.eos_token_count = 1;
        config.eos_token_ids[0] = next_random(&random) % vocab;
        tok.token_bytes = token_bytes;
        tok.token_lens = token_lens;
        tok.vocab_size = vocab;
        for (index = 0; index < vocab; ++index) {
            const uint32_t pick = next_random(&random) % 16U;

            logits[index] =
                ((float)(next_random(&random) % levels) -
                 (float)(levels / 2U)) * 0.1f;
            token_bytes[index] = (char *)(pick < 4U ? controls[pick] : "a");
            token_lens[index] = strlen(token_bytes[index]);
        }
        check("set init",
              lis_cli_token_set_init(&set, vocab) == LIS_STATUS_OK);
        for (index = 0; index < history_count; ++index) {
            /* Often the last ID, and often a repeat. */
            history[index] = next_random(&random) % 4U == 0U
                ? vocab - 1U : next_random(&random) % vocab;
            check("set add",
                  lis_cli_token_set_add(&set, history[index]) ==
                      LIS_STATUS_OK);
        }
        if (!selection_matches(policy, logits, vocab, &config,
                               round % 3U == 0U ? NULL : &tok, history,
                               history_count, &set)) {
            fprintf(stderr, "FAIL: selection round %zu vocab %zu\n", round,
                    vocab);
            ++g_failures;
            lis_cli_token_set_destroy(&set);
            return;
        }
        ++cases;
        lis_cli_token_set_destroy(&set);
    }
    printf("driver internals: %zu selections match the reference\n", cases);
}

static void test_token_set_limits(void)
{
    lis_cli_token_set set;

    check("set of eight", lis_cli_token_set_init(&set, 8U) == LIS_STATUS_OK &&
                              g_calloc_bytes == 1U);
    lis_cli_token_set_destroy(&set);
    check("set of nine", lis_cli_token_set_init(&set, 9U) == LIS_STATUS_OK &&
                             g_calloc_bytes == 2U);
    check("last ID", lis_cli_token_set_add(&set, 8U) == LIS_STATUS_OK);
    check("ID past the end",
          lis_cli_token_set_add(&set, 9U) == LIS_STATUS_LIMIT_EXCEEDED);
    check("only the last ID is set", set.bits[0] == 0U && set.bits[1] == 1U);
    lis_cli_token_set_destroy(&set);
    check("destroyed", set.bits == NULL && set.vocab_size == 0U);

    g_fail_calloc = 1;
    check("no memory",
          lis_cli_token_set_init(&set, 9U) == LIS_STATUS_NO_MEMORY);
    g_fail_calloc = 0;
    check("empty after failure", set.bits == NULL && set.vocab_size == 0U);
    lis_cli_token_set_destroy(&set);
}

/* ===== Run identity ===== */

static void write_bytes(const char *path, const char *text)
{
    FILE *fp = fopen(path, "wb");

    check("write fixture", fp != NULL && fputs(text, fp) >= 0);
    if (fp != NULL) {
        fclose(fp);
    }
}

static void write_identity_files(void)
{
    write_bytes(MODEL_FILE, "model bytes");
    write_bytes(CONFIG_FILE, "config");
    write_bytes(INPUT_FILE, "0 1 2");
}

static void replace_model(void)
{
    write_bytes(DIR_PATH "/new", "MODEL BYTES");
    check("replace", rename(DIR_PATH "/new", MODEL_FILE) == 0);
}

static void truncate_model(void)
{
    check("truncate", truncate(MODEL_FILE, 4) == 0);
}

static void rewrite_model(void)
{
    /* Same size and inode; only the modification time tells. */
    const struct timespec times[2] = { { 0, UTIME_NOW }, { 1, 0 } };

    write_bytes(MODEL_FILE, "MODEL BYTES");
    check("touch", utimensat(AT_FDCWD, MODEL_FILE, times, 0) == 0);
}

static void remove_model(void)
{
    check("remove", remove(MODEL_FILE) == 0);
}

static void test_identity(void)
{
    static const struct {
        const char *label;
        void (*before_open)(void);
        void (*after_open)(void);
        lis_status expected;
    } cases[] = {
        { "unchanged", NULL, NULL, LIS_STATUS_OK },
        { "replaced", replace_model, NULL, LIS_STATUS_BAD_STATE },
        { "truncated", truncate_model, NULL, LIS_STATUS_BAD_STATE },
        { "rewritten", rewrite_model, NULL, LIS_STATUS_BAD_STATE },
        { "removed", remove_model, NULL, LIS_STATUS_IO },
        { "short read", NULL, truncate_model, LIS_STATUS_BAD_STATE },
        { "rewritten while read", NULL, rewrite_model, LIS_STATUS_BAD_STATE },
        /* The open file still has the original bytes. */
        { "replaced while read", NULL, replace_model, LIS_STATUS_OK },
    };
    const lis_cli_options options = {
        .model_path = DIR_PATH, .config_path = CONFIG_FILE,
        .token_path = INPUT_FILE, .context_length = 4, .batch_size = 1,
        .generation_limit = 1, .thread_count = 1
    };
    lis_loaded_model model = { 0 };
    size_t index;

    model.format = LIS_MODEL_FORMAT_HUGGINGFACE_LOCAL;
    model.metadata.config.family = LIS_MODEL_FAMILY_LLAMA3_DECODER;
    if (mkdir(DIR_PATH, 0755) != 0 && errno != EEXIST) {
        check("mkdir", 0);
        return;
    }
    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        lis_cli_identity identity;
        lis_perf_report perf;

        write_identity_files();
        lis_perf_report_init(&perf, 1, 0, NULL);
        check(cases[index].label,
              lis_cli_identity_begin(&options, &identity) == LIS_STATUS_OK &&
                  identity.status == LIS_STATUS_BAD_STATE);
        g_model_opens = 0;
        g_before_model_open = cases[index].before_open;
        g_after_model_open = cases[index].after_open;
        check(cases[index].label,
              lis_cli_identity_capture(&options, &model, "reference", &perf,
                                       &identity) == cases[index].expected);
        /* A failure must not turn into success, or read the file again. */
        check(cases[index].label,
              lis_cli_identity_capture(&options, &model, "reference", &perf,
                                       &identity) == cases[index].expected);
        g_before_model_open = NULL;
        g_after_model_open = NULL;
        check("model is read once", g_model_opens == 1U);
        check("model identity exists only on success",
              identity.model.valid == (cases[index].expected ==
                                       LIS_STATUS_OK));
        if (cases[index].expected == LIS_STATUS_OK) {
            lis_artifact_fingerprint direct;

            check("direct fingerprint",
                  cases[index].after_open != NULL ||
                      (lis_artifact_fingerprint_file(MODEL_FILE, &direct) ==
                           LIS_STATUS_OK &&
                       direct.digest == identity.model.digest &&
                       direct.size_bytes == identity.model.size_bytes));
            check("identity cost",
                  perf.cost_count[LIS_PERF_COST_IDENTITY] == 4U &&
                      perf.identity_bytes ==
                          identity.binary.size_bytes + 11U + 6U + 5U);
        }
    }
    write_identity_files();
    remove(INPUT_FILE);
    check("mkfifo", mkfifo(INPUT_FILE, 0600) == 0);
    {
        lis_cli_identity identity;

        check("pipe input is refused",
              lis_cli_identity_begin(&options, &identity) ==
                  LIS_STATUS_UNSUPPORTED);
    }
    remove(MODEL_FILE);
    remove(CONFIG_FILE);
    remove(INPUT_FILE);
    rmdir(DIR_PATH);
}

/* ===== Performance arithmetic with fixed times ===== */

static void read_stream(FILE *fp, char *out, size_t size)
{
    size_t got;

    rewind(fp);
    got = fread(out, 1, size - 1U, fp);
    out[got] = '\0';
    fclose(fp);
}

static void set_fixed_times(lis_perf_report *perf, uint64_t decodes)
{
    size_t index;

    lis_perf_report_init(perf, 1, 0, "t");
    for (index = 0; index < LIS_PERF_STAGE_COUNT; ++index) {
        lis_perf_stage_accumulate(perf, (lis_perf_stage_id)index, 1000000U, 0);
    }
    perf->stage_tokens[LIS_PERF_STAGE_PREFILL] = 3U;
    perf->stage_ns[LIS_PERF_STAGE_FIRST_DECODE] =
        decodes > 0U ? 2000000U : 0U;
    perf->stage_tokens[LIS_PERF_STAGE_FIRST_DECODE] = decodes > 0U;
    perf->stage_ns[LIS_PERF_STAGE_DECODE_STEADY_STATE] =
        decodes > 1U ? (decodes - 1U) * 4000000U : 0U;
    perf->stage_tokens[LIS_PERF_STAGE_DECODE_STEADY_STATE] =
        decodes > 1U ? decodes - 1U : 0U;
    perf->cost_ns[LIS_PERF_COST_TOKEN_SELECT] = 1500000U;
    perf->cost_count[LIS_PERF_COST_TOKEN_SELECT] = decodes + 1U;
    perf->cost_ns[LIS_PERF_COST_IDENTITY] = 7000000U;
    perf->cost_count[LIS_PERF_COST_IDENTITY] = 4U;
    perf->identity_bytes = 99U;
}

static void test_perf_arithmetic(void)
{
    /* TTFT = encode + init + prefill + first decode. */
    static const struct {
        uint64_t decodes;
        const char *summary;
        const char *json;
    } cases[] = {
        { 0U, "ttft_ms=3.000 itl_ms=0.000 tps_steady=0.000 "
              "tps_end_to_end=0.000\n",
          "\"ttft_ms\":3.000,\"itl_ms\":0.000,\"tps_steady\":0.000,"
          "\"tps_end_to_end\":0.000," },
        { 1U, "ttft_ms=5.000 itl_ms=0.000 tps_steady=0.000 "
              "tps_end_to_end=333.333\n",
          "\"ttft_ms\":5.000,\"itl_ms\":0.000,\"tps_steady\":0.000,"
          "\"tps_end_to_end\":333.333," },
        { 4U, "ttft_ms=5.000 itl_ms=4.000 tps_steady=250.000 "
              "tps_end_to_end=266.667\n",
          "\"ttft_ms\":5.000,\"itl_ms\":4.000,\"tps_steady\":250.000,"
          "\"tps_end_to_end\":266.667," },
    };
    const char *costs_json =
        "\"decode_steady_state\":{\"ns\":12000000,\"ms\":12.000,"
        "\"tokens\":3}},"
        "\"costs\":{\"token_select\":{\"ns\":1500000,\"ms\":1.500,"
        "\"count\":5},\"topk_scan\":{\"ns\":0,\"ms\":0.000,\"count\":0},"
        "\"identity\":{\"ns\":7000000,\"ms\":7.000,\"count\":4,"
        "\"bytes\":99}}}";
    const lis_cli_options options = { .thread_count = 1 };
    const lis_loaded_model model = { 0 };
    const lis_artifact_set_id set_id = {
        "aset1:000102030405060708090a0b0c0d0e0f", 1
    };
    const lis_artifact_fingerprint fingerprint = { 1U, 1U, 1 };
    const size_t tokens[4] = { 0 };
    lis_artifact_prompt_sequence prompt = { 0 };
    lis_artifact_run_report report = { 0 };
    lis_perf_report perf;
    char text[4096];
    size_t index;

    prompt.token_count = 3U;
    prompt.token_id_digest = fingerprint;
    report.path = "srcs/libs/test_driver_internals.json";
    report.artifact_set_id = &set_id;
    report.model_format_name = "safetensors";
    report.model_family_name = "llama3_decoder";
    report.backend_name = "reference";
    report.stop_reason_name = "decode_limit";
    report.options = &options;
    report.model = &model;
    report.binary_fingerprint = fingerprint;
    report.model_fingerprint = fingerprint;
    report.config_fingerprint = fingerprint;
    report.input_fingerprint = fingerprint;
    report.runtime_fingerprint = fingerprint;
    report.backend_fingerprint = fingerprint;
    report.selected_token_ids = tokens;
    report.selected_token_digest = fingerprint;
    report.emitted_token_ids = tokens;
    report.emitted_token_digest = fingerprint;
    report.kv_cache.valid = 1;
    report.prompt_sequences = &prompt;
    report.prompt_sequence_count = 1U;
    report.perf = &perf;
    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        FILE *fp = tmpfile();

        check("tmpfile", fp != NULL);
        if (fp == NULL) {
            return;
        }
        set_fixed_times(&perf, cases[index].decodes);
        lis_perf_report_emit(&perf, fp, 1, 3U, (size_t)cases[index].decodes);
        read_stream(fp, text, sizeof(text));
        check("perf summary", strstr(text, cases[index].summary) != NULL);
        check("no cost line among the stages",
              strstr(text, "perf-cost") == NULL);

        report.emitted_token_count = (size_t)cases[index].decodes;
        check("write report",
              lis_artifact_write_run_report(&report) == LIS_STATUS_OK);
        fp = fopen(report.path, "rb");
        check("open report", fp != NULL);
        if (fp == NULL) {
            return;
        }
        read_stream(fp, text, sizeof(text));
        check("perf JSON", strstr(text, cases[index].json) != NULL);
    }
    /* `text` still holds the last report. */
    check("costs JSON", strstr(text, costs_json) != NULL);
    remove(report.path);
    {
        FILE *fp = tmpfile();

        check("tmpfile", fp != NULL);
        if (fp == NULL) {
            return;
        }
        lis_perf_costs_emit(&perf, fp);
        read_stream(fp, text, sizeof(text));
        check("cost lines",
              strcmp(text,
                     "lis: perf-cost tag=t name=token_select ns=1500000 "
                     "ms=1.500 count=5\n"
                     "lis: perf-cost tag=t name=topk_scan ns=0 ms=0.000 "
                     "count=0\n"
                     "lis: perf-cost tag=t name=identity ns=7000000 "
                     "ms=7.000 count=4 bytes=99\n") == 0);
    }

    /* Without --perf nothing is timed or printed. */
    lis_perf_report_init(&perf, 0, 0, NULL);
    check("no clock when disabled", lis_perf_cost_start(&perf) == 0U);
    lis_perf_cost_add(&perf, LIS_PERF_COST_TOKEN_SELECT, 0, 1);
    check("no cost when disabled",
          perf.cost_ns[LIS_PERF_COST_TOKEN_SELECT] == 0U &&
              perf.cost_count[LIS_PERF_COST_TOKEN_SELECT] == 0U);
}

int main(void)
{
    test_selection_matches_reference();
    test_token_set_limits();
    test_identity();
    test_perf_arithmetic();
    if (g_failures != 0) {
        fprintf(stderr, "%d driver internals failure(s)\n", g_failures);
        return 1;
    }
    printf("driver internals tests passed\n");
    return 0;
}
