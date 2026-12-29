/* Included by test_cli.c. Covers --selection-policy on every generation path. */

#define POLICY_BASE "srcs/libs/test_cli_policy"

static void policy_append(char **argv, int *argc, const char *option,
                          const char *value)
{
    argv[(*argc)++] = (char *)option;
    if (value != NULL) {
        argv[(*argc)++] = (char *)value;
    }
}

/* Returns the exit code; policy may be NULL to leave the option out. */
static int policy_run(const char *model, const char *config,
                      const char *input_option, const char *input,
                      const char *prompt,
                      const char *generate, const char *policy,
                      const char *report, const char *trace, int diagnostics)
{
    char *argv[32] = { "lis" };
    int argc = 1;

    policy_append(argv, &argc, "--model", model);
    policy_append(argv, &argc, "--config", config);
    policy_append(argv, &argc, input_option, input);
    if (prompt != NULL) {
        policy_append(argv, &argc, "--prompt", prompt);
    }
    policy_append(argv, &argc, "--context", "32");
    policy_append(argv, &argc, "--batch", "1");
    policy_append(argv, &argc, "--generate", generate);
    if (policy != NULL) {
        policy_append(argv, &argc, "--selection-policy", policy);
    }
    if (report != NULL) {
        policy_append(argv, &argc, "--report-json", report);
    }
    if (trace != NULL) {
        policy_append(argv, &argc, "--trace-json", trace);
    }
    if (diagnostics) {
        policy_append(argv, &argc, "--diagnostics", NULL);
    }
    return run_cli_capture(argc, argv, POLICY_BASE ".out", POLICY_BASE ".err");
}

static const char g_policy_config[] =
    "{\"model_type\":\"llama\",\"num_hidden_layers\":1,"
    "\"hidden_size\":1,\"intermediate_size\":1,"
    "\"num_attention_heads\":1,\"num_key_value_heads\":1,"
    "\"head_dim\":1,\"vocab_size\":3,"
    "\"rope_theta\":10000.0,\"torch_dtype\":\"float32\","
    "\"max_position_embeddings\":32}";

static void policy_write_validation_model(const float *logits)
{
    expect_status("policy write model",
                  write_safetensors_file_with_data(
                      POLICY_BASE ".safetensors",
                      "{\"lis.validation_logits\":{\"dtype\":\"F32\","
                      "\"shape\":[1,3],\"data_offsets\":[0,12]}}",
                      logits, 3U * sizeof(*logits)),
                  LIS_STATUS_OK);
    expect_status("policy write config",
                  write_text_file(POLICY_BASE ".json", g_policy_config),
                  LIS_STATUS_OK);
    expect_status("policy write tokens",
                  write_text_file(POLICY_BASE ".txt", "0\n"), LIS_STATUS_OK);
}

/* The fixture returns the same logits at every step. */
static void test_cli_selection_policy_scores(void)
{
    static const struct {
        const char *name;
        float logits[3];
        const char *generate;
        const char *raw;
        const char *modified;
    } cases[] = {
        { "empty history", { 1.0f, 0.95f, 0.1f }, "1", " 0", " 0" },
        { "history [0]", { 1.0f, 0.95f, 0.1f }, "2", " 0 0", " 0 1" },
        /* Token 0 is generated twice, but is penalised once: 1/1.2 > 0.8. */
        { "repeated history", { 1.0f, 0.8f, 0.1f }, "3", " 0 0 0", " 0 0 0" },
        /* -1 * 1.2 = -1.2, which is below -1.1. */
        { "negative", { -1.0f, -1.1f, -5.0f }, "3", " 0 0 0", " 0 1 0" },
        { "zero is unchanged", { 0.0f, -0.1f, -1.0f }, "3", " 0 0 0",
          " 0 0 0" },
        { "tie takes the lowest ID", { 0.5f, 0.5f, 0.5f }, "3", " 0 0 0",
          " 0 1 2" },
    };
    size_t index;
    size_t mode;

    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        policy_write_validation_model(cases[index].logits);
        for (mode = 0; mode < 6U; ++mode) {
            static const char *const policies[3] = {
                NULL, "lis_policy_modified_greedy_v1", "raw_greedy"
            };
            const char *policy = policies[mode / 2U];
            char expected[64];
            char name[128];

            snprintf(name, sizeof(name), "policy %s mode %zu",
                     cases[index].name, mode);
            snprintf(expected, sizeof(expected), "generated_token_ids:%s\n",
                     mode / 2U == 2U ? cases[index].raw
                                     : cases[index].modified);
            expect_int(name,
                       policy_run(POLICY_BASE ".safetensors",
                                  POLICY_BASE ".json", "--tokens",
                                  POLICY_BASE ".txt", NULL,
                                  cases[index].generate,
                                  policy, NULL, NULL, (int)(mode % 2U)), 0);
            expect_file_equals(name, POLICY_BASE ".out", expected);
        }
    }
}

static void test_cli_selection_policy_control_tokens(void)
{
    /* IDs: a=0 b=1 begin_of_text=2 start_header=3 end_header=4 eot=5 c=6. */
    const float control_wins[10] = { 0.0f, 8.0f, 10.0f, 12.0f, 11.0f,
                                     -1.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float stop_wins[10] = { 0.0f, 8.0f, 10.0f, 11.0f, 11.0f,
                                  12.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const char *model = POLICY_BASE ".safetensors";
    const char *config = POLICY_BASE ".json";
    const char *tokenizer = POLICY_BASE "_tokenizer.json";
    const char *report = POLICY_BASE "_report.json";

    write_structural_token_fixtures(model, config, tokenizer, control_wins);
    expect_int("policy default hides control tokens",
               policy_run(model, config, "--hf-tokenizer", tokenizer, "a", "2",
                          NULL, report, NULL, 0), 0);
    expect_file_equals("policy default control stdout", POLICY_BASE ".out",
                       "bb\n");

    /* Raw selection keeps generating, and shows and records the token. */
    expect_int("policy raw selects control tokens",
               policy_run(model, config, "--hf-tokenizer", tokenizer, "a", "2",
                          "raw_greedy", report, NULL, 0), 0);
    expect_file_equals("policy raw control stdout", POLICY_BASE ".out",
                       "<|start_header_id|><|start_header_id|>\n");
    expect_file_contains("policy raw selected control IDs", report,
                         "\"selected_token_ids\":[3,3]");
    expect_file_contains("policy raw emitted control IDs", report,
                         "\"emitted_token_ids\":[3,3]");
    expect_file_contains("policy raw control stop reason", report,
                         "\"stop_reason\":\"decode_limit\"");

    write_structural_token_fixtures(model, config, tokenizer, stop_wins);
    expect_int("policy raw stops on eot",
               policy_run(model, config, "--hf-tokenizer", tokenizer, "a", "2",
                          "raw_greedy", report, NULL, 0), 0);
    expect_file_equals("policy raw eot stdout", POLICY_BASE ".out", "\n");
    expect_file_contains("policy raw eot selected", report,
                         "\"selected_token_ids\":[5]");
    expect_file_contains("policy raw eot emitted", report,
                         "\"emitted_token_ids\":[]");
    expect_file_contains("policy raw eot stop reason", report,
                         "\"stop_reason\":\"structural_control\"");

    /*
     * Every token is a control token, so the default finds no candidate and
     * stops. A Qwen3 config avoids the Llama prompt wrapper, which would need
     * ordinary tokens.
     */
    policy_write_validation_model((const float[3]){ 0.1f, 0.3f, 0.2f });
    expect_status("policy write control-only config",
                  write_text_file(
                      config,
                      "{\"model_type\":\"qwen3\","
                      "\"architectures\":[\"Qwen3ForCausalLM\"],"
                      "\"num_hidden_layers\":1,\"hidden_size\":2,"
                      "\"intermediate_size\":2,\"num_attention_heads\":1,"
                      "\"num_key_value_heads\":1,\"head_dim\":2,"
                      "\"vocab_size\":3,\"rope_theta\":10000.0,"
                      "\"rms_norm_eps\":1e-6,\"attention_bias\":false,"
                      "\"use_sliding_window\":false,"
                      "\"hidden_act\":\"silu\","
                      "\"torch_dtype\":\"bfloat16\","
                      "\"max_position_embeddings\":32}"),
                  LIS_STATUS_OK);
    expect_status("policy write control-only tokenizer",
                  write_text_file(
                      tokenizer,
                      "{\"added_tokens\":["
                      "{\"id\":0,"
                      "\"content\":\"<|begin_of_text|>\"}],"
                      "\"model\":{\"type\":\"BPE\",\"vocab\":{"
                      "\"<|begin_of_text|>\":0,"
                      "\"<|start_header_id|>\":1,"
                      "\"<|end_header_id|>\":2},\"merges\":[]}}"),
                  LIS_STATUS_OK);
    expect_int("policy default has no candidate",
               policy_run(model, config, "--hf-tokenizer", tokenizer,
                          "<|begin_of_text|>", "2", NULL, report, NULL, 0),
               0);
    expect_file_equals("policy no candidate stdout", POLICY_BASE ".out",
                       "\n");
    expect_file_contains("policy no candidate stop reason", report,
                         "\"stop_reason\":\"structural_control\"");
    expect_int("policy raw among control tokens",
               policy_run(model, config, "--hf-tokenizer", tokenizer,
                          "<|begin_of_text|>", "2", "raw_greedy", report,
                          NULL, 0), 0);
    expect_file_contains("policy raw among control IDs", report,
                         "\"selected_token_ids\":[1,1]");
    remove(report);
    remove(tokenizer);
}

static char *policy_runtime_digest(const char *path)
{
    static const char key[] =
        "\"fingerprint\":{\"algorithm\":\"fnv1a64\",\"hex\":\"";
    char *text = read_file_content(path);
    char *runtime = text != NULL ? strstr(text, "\"runtime\":{") : NULL;
    char *digest = runtime != NULL ? strstr(runtime, key) : NULL;
    char *copy = NULL;

    if (digest != NULL) {
        copy = calloc(1, 17);
        if (copy != NULL) {
            memcpy(copy, digest + sizeof(key) - 1U, 16);
        }
    }
    free(text);
    return copy;
}

/* A real forward pass whose normalised hidden state is 1, so logits = head. */
static void policy_write_llama_model(const float head[3])
{
    const size_t head_bytes = 3U * sizeof(*head);
    FILE *fp;

    if (system("mkdir -p " POLICY_BASE "_llama") != 0) {
        ++g_failures;
    }
    expect_status("policy write llama",
                  write_llama_checkpoint_fixture(
                      POLICY_BASE "_llama/model.safetensors", 1),
                  LIS_STATUS_OK);
    expect_status("policy write llama config",
                  write_text_file(POLICY_BASE "_llama/config.json",
                                  g_policy_config),
                  LIS_STATUS_OK);
    fp = fopen(POLICY_BASE "_llama/model.safetensors", "r+b");
    if (fp == NULL || fseek(fp, -(long)head_bytes, SEEK_END) != 0 ||
        fwrite(head, head_bytes, 1, fp) != 1U || fclose(fp) != 0) {
        fprintf(stderr, "policy could not set the llama head\n");
        ++g_failures;
    }
}

static void test_cli_selection_policy_forward_and_reports(void)
{
    const char *model = POLICY_BASE "_llama";
    const char *config = POLICY_BASE "_llama/config.json";
    const char *tokens = POLICY_BASE ".txt";
    const char *report = POLICY_BASE "_report.json";
    const char *trace = POLICY_BASE "_trace.json";
    char *omitted = NULL;
    char *named = NULL;
    char *raw = NULL;

    expect_status("policy write llama tokens",
                  write_text_file(POLICY_BASE ".txt", "0\n"), LIS_STATUS_OK);
    policy_write_llama_model((const float[3]){ 1.0f, 0.95f, 0.1f });

    expect_int("policy forward omitted",
               policy_run(model, config, "--tokens", tokens, NULL, "3", NULL,
                          report, NULL, 0), 0);
    expect_file_equals("policy forward omitted IDs", POLICY_BASE ".out",
                       "generated_token_ids: 0 1 0\n");
    expect_file_contains("policy forward omitted record", report,
                         "\"selection_policy\":"
                         "\"lis_policy_modified_greedy_v1\"}}");
    omitted = policy_runtime_digest(report);

    expect_int("policy forward named default",
               policy_run(model, config, "--tokens", tokens, NULL, "3",
                          "lis_policy_modified_greedy_v1", report, NULL, 0),
               0);
    expect_file_equals("policy forward named IDs", POLICY_BASE ".out",
                       "generated_token_ids: 0 1 0\n");
    named = policy_runtime_digest(report);

    expect_int("policy forward raw",
               policy_run(model, config, "--tokens", tokens, NULL, "3",
                          "raw_greedy", report, trace, 0), 0);
    expect_file_equals("policy forward raw IDs", POLICY_BASE ".out",
                       "generated_token_ids: 0 0 0\n");
    expect_file_contains("policy forward raw record", report,
                         "\"selection_policy\":\"raw_greedy\"}}");
    raw = policy_runtime_digest(report);
    expect_file_occurrences("policy raw never shifted", trace,
                            "\"repetition_penalty_changed_selection\":false",
                            3U);
    expect_file_occurrences("policy raw never penalised", trace,
                            "\"penalized_token_count\":0", 3U);
    expect_file_occurrences("policy raw always greedy", trace,
                            "\"decision_class\":\"greedy\"", 3U);

    if (omitted == NULL || named == NULL || raw == NULL ||
        strcmp(omitted, named) != 0 || strcmp(omitted, raw) == 0) {
        fprintf(stderr, "policy runtime fingerprints are wrong\n");
        ++g_failures;
    }
    free(omitted);
    free(named);
    free(raw);
    remove(report);
    remove(trace);

    expect_int("policy unknown name",
               policy_run(model, config, "--tokens", tokens, NULL, "3", "top_p",
                          report, trace, 0), 1);
    expect_file_empty("policy unknown stdout", POLICY_BASE ".out");
    expect_file_contains("policy unknown stderr", POLICY_BASE ".err",
                         "unknown --selection-policy");
    expect_file_missing("policy unknown report", report);
    expect_file_missing("policy unknown trace", trace);
}

static void test_cli_selection_policy_forced_prefix(void)
{
    static const struct {
        const char *binding_sha;
        const char *policy;
        int expected;
        const char *selected;
    } cases[] = {
        { LIS_SELECTION_POLICY_MODIFIED_GREEDY_SHA256, NULL, 0, "[2]" },
        { LIS_SELECTION_POLICY_RAW_GREEDY_SHA256, "raw_greedy", 0, "[0]" },
        { LIS_SELECTION_POLICY_RAW_GREEDY_SHA256, NULL, 1, NULL },
        { LIS_SELECTION_POLICY_MODIFIED_GREEDY_SHA256, "raw_greedy", 1,
          NULL },
    };
    const char *binding = POLICY_BASE "_binding.json";
    const char *report = POLICY_BASE "_report.json";
    size_t index;

    expect_status("policy write llama tokens",
                  write_text_file(POLICY_BASE ".txt", "0\n"), LIS_STATUS_OK);
    /* After the prefix 0 1, only token 2 is free of the penalty. */
    policy_write_llama_model((const float[3]){ 1.0f, 0.95f, 0.9f });
    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        char *argv[32] = { "lis" };
        int argc = 1;
        char name[64];

        snprintf(name, sizeof(name), "policy forced prefix %zu", index);
        remove(report);
        expect_int(name,
                   write_forced_binding_variant(binding, 1, 2U, 2U, 2U, 3U,
                                                cases[index].binding_sha, 1,
                                                ""), 1);
        policy_append(argv, &argc, "--model", POLICY_BASE "_llama");
        policy_append(argv, &argc, "--config",
                      POLICY_BASE "_llama/config.json");
        policy_append(argv, &argc, "--tokens", POLICY_BASE ".txt");
        policy_append(argv, &argc, "--context", "8");
        policy_append(argv, &argc, "--batch", "1");
        policy_append(argv, &argc, "--generate", "3");
        policy_append(argv, &argc, "--forced-prefix", "0 1");
        policy_append(argv, &argc, "--forced-prefix-binding-json", binding);
        policy_append(argv, &argc, "--report-json", report);
        if (cases[index].policy != NULL) {
            policy_append(argv, &argc, "--selection-policy",
                          cases[index].policy);
        }
        expect_int(name, run_cli_capture(argc, argv, POLICY_BASE ".out",
                                         POLICY_BASE ".err"),
                   cases[index].expected);
        if (cases[index].selected != NULL) {
            char expected[64];

            snprintf(expected, sizeof(expected), "\"selected_token_ids\":%s",
                     cases[index].selected);
            expect_file_contains(name, report, expected);
        } else {
            expect_file_contains(name, POLICY_BASE ".err",
                                 "does not match the applied prefix or "
                                 "runtime policy");
            expect_file_missing(name, report);
        }
    }
    remove(binding);
    remove(report);
}

static void test_cli_selection_policy(void)
{
    test_cli_selection_policy_scores();
    test_cli_selection_policy_control_tokens();
    test_cli_selection_policy_forward_and_reports();
    test_cli_selection_policy_forced_prefix();
    remove(POLICY_BASE ".safetensors");
    remove(POLICY_BASE ".json");
    remove(POLICY_BASE ".txt");
    remove(POLICY_BASE ".out");
    remove(POLICY_BASE ".err");
    remove(POLICY_BASE "_llama/model.safetensors");
    remove(POLICY_BASE "_llama/config.json");
    if (system("rmdir " POLICY_BASE "_llama") != 0) {
        /* best effort cleanup */
    }
}
