/* Included by test_cli.c. Checks how one CLI run creates its artifact files. */

static size_t s_random_calls;
static int s_random_fails;

/* Replaces the libc function in this test binary only. */
ssize_t getrandom(void *buffer, size_t size, unsigned int flags)
{
    ssize_t got;
    int fd;

    (void)flags;
    ++s_random_calls;
    if (s_random_fails) {
        errno = ENOSYS;
        return -1;
    }
    fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) {
        return -1;
    }
    got = read(fd, buffer, size);
    close(fd);
    return got;
}

#define ARTIFACT_FILES_DIR "srcs/libs/test_artifact_files"
#define ARTIFACT_FILES_OUT ARTIFACT_FILES_DIR "/stdout"
#define ARTIFACT_FILES_ERR ARTIFACT_FILES_DIR "/stderr"
#define ARTIFACT_FILES_COUNT 4U

static const struct {
    const char *flag;
    const char *path;
} s_artifact_files[ARTIFACT_FILES_COUNT] = {
    { "--report-json", ARTIFACT_FILES_DIR "/report.json" },
    { "--report-md", ARTIFACT_FILES_DIR "/report.md" },
    { "--trace-json", ARTIFACT_FILES_DIR "/decode.json" },
    { "--layer-trace-json", ARTIFACT_FILES_DIR "/layer.json" }
};

/* Run with the artifacts in the bit set `requested`. `replacement` is used as
 * the path of every artifact when it is not NULL. */
static int run_artifact_files(unsigned int requested, int diagnostics,
                              const char *forced_prefix,
                              const char *replacement)
{
    char *argv[32];
    int argc = 0;
    size_t index;

#define ARG(value) argv[argc++] = (char *)(value)
    ARG("lis");
    ARG("--model"); ARG(ARTIFACT_FILES_DIR);
    ARG("--config"); ARG(ARTIFACT_FILES_DIR "/config.json");
    ARG("--tokens"); ARG(ARTIFACT_FILES_DIR "/tokens.txt");
    ARG("--context"); ARG("8");
    ARG("--batch"); ARG("1");
    ARG("--generate"); ARG("2");
    if (diagnostics) {
        ARG("--diagnostics");
    }
    if (forced_prefix != NULL) {
        ARG("--forced-prefix"); ARG(forced_prefix);
    }
    if ((requested & 8U) != 0U) {
        ARG("--layer-checkpoints"); ARG("0");
    }
    for (index = 0; index < ARTIFACT_FILES_COUNT; ++index) {
        if ((requested & (1U << index)) != 0U) {
            ARG(s_artifact_files[index].flag);
            ARG(replacement != NULL ? replacement
                                    : s_artifact_files[index].path);
        }
    }
#undef ARG
    s_random_calls = 0;
    return run_cli_capture(argc, argv, ARTIFACT_FILES_OUT, ARTIFACT_FILES_ERR);
}

static void remove_artifact_files(void)
{
    size_t index;

    for (index = 0; index < ARTIFACT_FILES_COUNT; ++index) {
        remove(s_artifact_files[index].path);
    }
}

static int prepare_artifact_files(void)
{
    if (system("mkdir -p " ARTIFACT_FILES_DIR) != 0 ||
        write_llama_checkpoint_fixture_with_embeddings(
            ARTIFACT_FILES_DIR "/model.safetensors", 2,
            1.0f, -2.0f, 3.0f) != LIS_STATUS_OK ||
        write_text_file(
            ARTIFACT_FILES_DIR "/config.json",
            "{\"model_type\":\"llama\",\"num_hidden_layers\":2,"
            "\"hidden_size\":1,\"intermediate_size\":1,"
            "\"num_attention_heads\":1,\"num_key_value_heads\":1,"
            "\"head_dim\":1,\"vocab_size\":3,"
            "\"rope_theta\":10000.0,\"torch_dtype\":\"float32\","
            "\"max_position_embeddings\":8}") != LIS_STATUS_OK ||
        write_text_file(ARTIFACT_FILES_DIR "/tokens.txt", "0 1\n") !=
            LIS_STATUS_OK) {
        fprintf(stderr, "artifact files fixture failed\n");
        ++g_failures;
        return 0;
    }
    return 1;
}

static void finish_artifact_files(void)
{
    remove_artifact_files();
    remove(ARTIFACT_FILES_DIR "/model.safetensors");
    remove(ARTIFACT_FILES_DIR "/config.json");
    remove(ARTIFACT_FILES_DIR "/tokens.txt");
    remove(ARTIFACT_FILES_OUT);
    remove(ARTIFACT_FILES_ERR);
    rmdir(ARTIFACT_FILES_DIR);
}

/* Every run samples its artifact set ID once, before inference, whether or
 * not it writes an artifact. Without random bytes it must stop there. */
static void test_cli_random_source_policy(void)
{
    static const struct {
        const char *name;
        unsigned int requested;
        int diagnostics;
        const char *forced_prefix;
    } cases[] = {
        { "random: no artifact", 0U, 0, NULL },
        { "random: diagnostics only", 0U, 1, NULL },
        { "random: report JSON", 1U, 0, NULL },
        { "random: report Markdown", 2U, 0, NULL },
        { "random: decode trace", 4U, 0, NULL },
        { "random: layer trace", 8U, 0, NULL },
        { "random: all artifacts", 15U, 1, NULL },
        { "random: forced prefix", 0U, 1, "1" }
    };
    size_t index;

    if (!prepare_artifact_files()) {
        return;
    }
    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        size_t file;

        remove_artifact_files();
        expect_int(cases[index].name,
                   run_artifact_files(cases[index].requested,
                                      cases[index].diagnostics,
                                      cases[index].forced_prefix, NULL), 0);
        expect_int(cases[index].name, (int)s_random_calls, 1);
        for (file = 0; file < ARTIFACT_FILES_COUNT; ++file) {
            expect_int(cases[index].name,
                       access(s_artifact_files[file].path, F_OK) == 0,
                       (cases[index].requested & (1U << file)) != 0U);
        }

        remove_artifact_files();
        s_random_fails = 1;
        expect_int(cases[index].name,
                   run_artifact_files(cases[index].requested,
                                      cases[index].diagnostics,
                                      cases[index].forced_prefix, NULL), 1);
        s_random_fails = 0;
        expect_file_empty(cases[index].name, ARTIFACT_FILES_OUT);
        expect_file_contains(cases[index].name, ARTIFACT_FILES_ERR,
                             "random source failed before inference");
        for (file = 0; file < ARTIFACT_FILES_COUNT; ++file) {
            expect_file_missing(cases[index].name,
                                s_artifact_files[file].path);
        }
    }
    finish_artifact_files();
}

/* All artifact writers take the file mode from the umask, replace an existing
 * file, and turn a failed write into a failed run. */
static void test_cli_artifact_file_policy(void)
{
    static const struct {
        mode_t mask;
        unsigned int mode;
    } masks[] = { { 0077, 0600U }, { 0022, 0644U }, { 0002, 0664U } };
    size_t index;
    size_t file;

    if (!prepare_artifact_files()) {
        return;
    }
    for (index = 0; index < sizeof(masks) / sizeof(masks[0]); ++index) {
        const mode_t previous = umask(masks[index].mask);

        remove_artifact_files();
        expect_int("artifact mode run", run_artifact_files(15U, 0, NULL, NULL),
                   0);
        umask(previous);
        for (file = 0; file < ARTIFACT_FILES_COUNT; ++file) {
            struct stat info;

            if (stat(s_artifact_files[file].path, &info) != 0) {
                fprintf(stderr, "artifact mode: missing %s\n",
                        s_artifact_files[file].path);
                ++g_failures;
                continue;
            }
            expect_int(s_artifact_files[file].flag,
                       (int)(info.st_mode & 0777), (int)masks[index].mode);
        }
    }

    for (file = 0; file < ARTIFACT_FILES_COUNT; ++file) {
        const char *path = s_artifact_files[file].path;
        const char *old_text = "stale content that must disappear";

        expect_status("artifact replace fixture",
                      write_text_file(path, old_text), LIS_STATUS_OK);
        expect_int("artifact replaces a file",
                   run_artifact_files(1U << file, 0, NULL, NULL), 0);
        expect_file_not_contains("artifact replaced", path, old_text);
        expect_int("artifact missing directory",
                   run_artifact_files(1U << file, 0, NULL,
                                      ARTIFACT_FILES_DIR "/absent/file"), 1);
        if (access("/dev/full", W_OK) == 0) {
            expect_int(s_artifact_files[file].flag,
                       run_artifact_files(1U << file, 0, NULL, "/dev/full"),
                       1);
        }
    }
    finish_artifact_files();
}
