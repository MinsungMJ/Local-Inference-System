static void test_cli_layer_trace_json_fingerprint_stable(void)
{
    const char *model_path = "srcs/libs/test_layer_trace_fp/model.safetensors";
    const char *config_path = "srcs/libs/test_layer_trace_fp/config.json";
    const char *token_path = "srcs/libs/test_layer_trace_fp.txt";
    const char *report_path = "srcs/libs/test_layer_trace_fp_report.json";
    const char *trace_path = "srcs/libs/test_layer_trace_fp_trace.json";
    const char *stdout_path = "srcs/libs/test_layer_trace_fp.out";
    const char *stderr_path = "srcs/libs/test_layer_trace_fp.err";
    const char *config_json =
        "{\"model_type\":\"llama\",\"num_hidden_layers\":1,"
        "\"hidden_size\":1,\"intermediate_size\":1,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"head_dim\":1,\"vocab_size\":3,"
        "\"rope_theta\":10000.0,\"torch_dtype\":\"float32\","
        "\"max_position_embeddings\":8}";
    char *argv[] = {
        "lis",
        "--model", "srcs/libs/test_layer_trace_fp",
        "--config", "srcs/libs/test_layer_trace_fp/config.json",
        "--tokens", "srcs/libs/test_layer_trace_fp.txt",
        "--context", "8",
        "--batch", "1",
        "--generate", "1",
        "--report-json", "srcs/libs/test_layer_trace_fp_report.json",
        "--trace-json", "srcs/libs/test_layer_trace_fp_trace.json",
    };

    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(report_path);
    remove(trace_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("mkdir -p srcs/libs/test_layer_trace_fp") != 0) {
        fprintf(stderr, "mkdir layer_trace fp fixture failed\n");
        ++g_failures;
        return;
    }
    expect_status("layer trace fp write config",
                  write_text_file(config_path, config_json), LIS_STATUS_OK);
    expect_status("layer trace fp write model",
                  write_llama_checkpoint_fixture(model_path, 1),
                  LIS_STATUS_OK);
    expect_status("layer trace fp write tokens",
                  write_text_file(token_path, "0\n"), LIS_STATUS_OK);
    expect_int("layer trace fp stable run",
               run_cli_capture(17, argv, stdout_path, stderr_path), 0);
    {
        char *r = read_file_content(report_path);
        char *t = read_file_content(trace_path);
        expect_int("layer trace fp report exists", r != NULL ? 0 : 1, 0);
        expect_int("layer trace fp trace exists", t != NULL ? 0 : 1, 0);
        if (r != NULL) free(r);
        if (t != NULL) free(t);
    }
    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(report_path);
    remove(trace_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("rmdir srcs/libs/test_layer_trace_fp 2>/dev/null") != 0) {
        /* best effort */
    }
}

static void test_cli_layer_trace_json_precision_path(void)
{
    const char *model_path = "srcs/libs/test_layer_trace_pp/model.safetensors";
    const char *config_path = "srcs/libs/test_layer_trace_pp/config.json";
    const char *token_path = "srcs/libs/test_layer_trace_pp.txt";
    const char *layer_trace_path = "srcs/libs/test_layer_trace_pp.json";
    const char *stdout_path = "srcs/libs/test_layer_trace_pp.out";
    const char *stderr_path = "srcs/libs/test_layer_trace_pp.err";
    const char *config_json =
        "{\"model_type\":\"llama\",\"num_hidden_layers\":1,"
        "\"hidden_size\":1,\"intermediate_size\":1,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"head_dim\":1,\"vocab_size\":3,"
        "\"rope_theta\":10000.0,\"torch_dtype\":\"float32\","
        "\"max_position_embeddings\":8}";
    char *argv[] = {
        "lis",
        "--model", "srcs/libs/test_layer_trace_pp",
        "--config", "srcs/libs/test_layer_trace_pp/config.json",
        "--tokens", "srcs/libs/test_layer_trace_pp.txt",
        "--context", "8",
        "--batch", "1",
        "--generate", "1",
        "--layer-checkpoints", "0",
        "--layer-trace-json", "srcs/libs/test_layer_trace_pp.json",
    };

    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(layer_trace_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("mkdir -p srcs/libs/test_layer_trace_pp") != 0) {
        fprintf(stderr, "mkdir layer_trace pp fixture failed\n");
        ++g_failures;
        return;
    }
    expect_status("layer trace pp write config",
                  write_text_file(config_path, config_json), LIS_STATUS_OK);
    expect_status("layer trace pp write model",
                  write_llama_checkpoint_fixture(model_path, 1),
                  LIS_STATUS_OK);
    expect_status("layer trace pp write tokens",
                  write_text_file(token_path, "0\n"), LIS_STATUS_OK);
    expect_int("layer trace pp path run",
               run_cli_capture(17, argv, stdout_path, stderr_path), 0);
    expect_file_contains("layer trace pp precision_path", layer_trace_path,
                         "\"precision_path\":\"f32_accum;weights=");
    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(layer_trace_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("rmdir srcs/libs/test_layer_trace_pp 2>/dev/null") != 0) {
        /* best effort */
    }
}

static void test_cli_layer_trace_json_attn_scale_exclusion(void)
{
    const char *model_path = "srcs/libs/test_layer_trace_att/model.safetensors";
    const char *config_path = "srcs/libs/test_layer_trace_att/config.json";
    const char *token_path = "srcs/libs/test_layer_trace_att.txt";
    const char *layer_trace_path = "srcs/libs/test_layer_trace_att.json";
    const char *stdout_path = "srcs/libs/test_layer_trace_att.out";
    const char *stderr_path = "srcs/libs/test_layer_trace_att.err";
    const char *config_json =
        "{\"model_type\":\"llama\",\"num_hidden_layers\":2,"
        "\"hidden_size\":1,\"intermediate_size\":1,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"head_dim\":1,\"vocab_size\":3,"
        "\"rope_theta\":10000.0,\"torch_dtype\":\"float32\","
        "\"max_position_embeddings\":8}";
    char *argv[] = {
        "lis",
        "--model", "srcs/libs/test_layer_trace_att",
        "--config", "srcs/libs/test_layer_trace_att/config.json",
        "--tokens", "srcs/libs/test_layer_trace_att.txt",
        "--context", "8",
        "--batch", "1",
        "--generate", "1",
        "--layer-checkpoints", "0",
        "--layer-trace-json", "srcs/libs/test_layer_trace_att.json",
    };

    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(layer_trace_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("mkdir -p srcs/libs/test_layer_trace_att") != 0) {
        fprintf(stderr, "mkdir layer_trace att fixture failed\n");
        ++g_failures;
        return;
    }
    expect_status("layer trace att write config",
                  write_text_file(config_path, config_json), LIS_STATUS_OK);
    expect_status("layer trace att write model",
                  write_llama_checkpoint_fixture(model_path, 2),
                  LIS_STATUS_OK);
    expect_status("layer trace att write tokens",
                  write_text_file(token_path, "0\n"), LIS_STATUS_OK);
    expect_int("layer trace att run",
               run_cli_capture(17, argv, stdout_path, stderr_path), 0);
    expect_file_contains("layer trace att stderr attn_scale", stderr_path,
                         "name=layer.1.attn_scale value=");
    {
        char *json = read_file_content(layer_trace_path);
        if (json != NULL) {
            if (strstr(json, ".attn_scale") != NULL) {
                fprintf(stderr, "layer trace att json attn_scale: "
                                "unexpected .attn_scale entry\n");
                ++g_failures;
            }
            free(json);
        }
    }
    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(layer_trace_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("rmdir srcs/libs/test_layer_trace_att 2>/dev/null") != 0) {
        /* best effort */
    }
}

/* Layer-1 Q and K projections become the identity, so with hidden size 1
 * every score is +/-1 according to the signs of the two embeddings. */
static lis_status write_layer1_attention_fixture(const char *path)
{
    const float identity[2] = { 1.0f, 1.0f };
    /* 3 embeddings, 9 values per layer, final norm, and a 3-row lm_head. */
    const long value_count = 3 + 2 * 9 + 1 + 3;
    const long layer1_q_index = 3 + 9;
    lis_status status = write_llama_checkpoint_fixture_with_embeddings(
        path, 2, 1.0f, -2.0f, 3.0f);
    FILE *fp = NULL;

    if (status != LIS_STATUS_OK) {
        return status;
    }
    fp = fopen(path, "r+b");
    if (fp == NULL) {
        return LIS_STATUS_IO;
    }
    if (fseek(fp, -(value_count - layer1_q_index) * (long)sizeof(float),
              SEEK_END) != 0 ||
        fwrite(identity, sizeof(identity), 1, fp) != 1) {
        status = LIS_STATUS_IO;
    }
    if (fclose(fp) != 0) {
        status = LIS_STATUS_IO;
    }
    return status;
}

/* Copy the statistics that follow one checkpoint name. */
static int read_checkpoint_stats(const char *path, const char *name,
                                 char *out, size_t out_size)
{
    char *text = read_file_content(path);
    char needle[96];
    const char *start = NULL;
    size_t length = 0;

    out[0] = '\0';
    if (text == NULL) {
        return 0;
    }
    snprintf(needle, sizeof(needle), " name=%s ", name);
    start = strstr(text, needle);
    if (start != NULL) {
        start += strlen(needle);
        length = strcspn(start, "\n");
        if (length < out_size) {
            memcpy(out, start, length);
            out[length] = '\0';
        }
    }
    free(text);
    return out[0] != '\0';
}

/* The FP32 K diagnostic reads K for every position up to the observed step,
 * so earlier positions must be captured before that step is reached. With an
 * F32 KV cache it must agree with the scores the forward pass used. */
static void test_cli_layer1_fp32_k_history(void)
{
    static const struct {
        const char *tokens;
        const char *step;
        const char *shape;
    } cases[] = {
        { "0 1 0\n", "0", "shape=[3] " },
        { "1 0 1 1\n", "0", "shape=[4] " },
        { "1\n", "0", "shape=[1] " },
        { "0 1\n", "1", "shape=[3] " },
        { "1 0\n", "2", "shape=[4] " }
    };
    const char *model_path = "srcs/libs/test_layer1_k/model.safetensors";
    const char *config_path = "srcs/libs/test_layer1_k/config.json";
    const char *token_path = "srcs/libs/test_layer1_k.txt";
    const char *stdout_path = "srcs/libs/test_layer1_k.out";
    const char *stderr_path = "srcs/libs/test_layer1_k.err";
    const char *config_json =
        "{\"model_type\":\"llama\",\"num_hidden_layers\":2,"
        "\"hidden_size\":1,\"intermediate_size\":1,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,"
        "\"head_dim\":1,\"vocab_size\":3,"
        "\"rope_theta\":10000.0,\"torch_dtype\":\"float32\","
        "\"max_position_embeddings\":8}";
    size_t index;

    if (system("mkdir -p srcs/libs/test_layer1_k") != 0) {
        fprintf(stderr, "mkdir layer-1 K fixture failed\n");
        ++g_failures;
        return;
    }
    expect_status("layer-1 K write config",
                  write_text_file(config_path, config_json), LIS_STATUS_OK);
    expect_status("layer-1 K write model",
                  write_layer1_attention_fixture(model_path), LIS_STATUS_OK);

    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        char step[8];
        char used[256];
        char rebuilt[256];
        char *argv[] = {
            "lis",
            "--model", "srcs/libs/test_layer1_k",
            "--config", "srcs/libs/test_layer1_k/config.json",
            "--tokens", "srcs/libs/test_layer1_k.txt",
            "--context", "8",
            "--batch", "1",
            "--generate", "2",
            "--layer-checkpoints", step,
        };

        snprintf(step, sizeof(step), "%s", cases[index].step);
        expect_status("layer-1 K write tokens",
                      write_text_file(token_path, cases[index].tokens),
                      LIS_STATUS_OK);
        expect_int("layer-1 K run",
                   run_cli_capture(15, argv, stdout_path, stderr_path), 0);
        expect_int("layer-1 scores reported",
                   read_checkpoint_stats(stderr_path,
                                         "layer.1.attn_scores_head0",
                                         used, sizeof(used)), 1);
        expect_int("layer-1 FP32 K scores reported",
                   read_checkpoint_stats(stderr_path,
                                         "layer.1.attn_scores_head0_fp32k",
                                         rebuilt, sizeof(rebuilt)), 1);
        expect_int("layer-1 K covers every position",
                   strncmp(rebuilt, cases[index].shape,
                           strlen(cases[index].shape)), 0);
        expect_string_equals("layer-1 FP32 K history", rebuilt,
                             strlen(rebuilt), used);
    }

    remove(model_path);
    remove(config_path);
    remove(token_path);
    remove(stdout_path);
    remove(stderr_path);
    if (system("rmdir srcs/libs/test_layer1_k 2>/dev/null") != 0) {
        /* best effort */
    }
}
