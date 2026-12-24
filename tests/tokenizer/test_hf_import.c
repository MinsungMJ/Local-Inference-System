#include "lis/tokenizer.h"
#include "hf_reference_ids.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass;
static int g_fail;

static void expect_status(const char *label, lis_status got,
                          lis_status expected)
{
    if (got == expected) {
        ++g_pass;
    } else {
        fprintf(stderr, "FAIL: %s: expected %s, got %s\n", label,
                lis_status_name(expected), lis_status_name(got));
        ++g_fail;
    }
}

static void expect_size(const char *label, size_t got, size_t expected)
{
    if (got == expected) {
        ++g_pass;
    } else {
        fprintf(stderr, "FAIL: %s: expected %zu, got %zu\n", label,
                expected, got);
        ++g_fail;
    }
}

static void expect_bytes(const char *label, const char *got, size_t got_len,
                         const char *expected, size_t expected_len)
{
    if (got_len == expected_len &&
        (got_len == 0 || memcmp(got, expected, expected_len) == 0)) {
        ++g_pass;
    } else {
        fprintf(stderr, "FAIL: %s: byte string mismatch (got %zu, want %zu)\n",
                label, got_len, expected_len);
        ++g_fail;
    }
}

static int write_file(const char *path, const char *content, size_t len)
{
    FILE *fp = fopen(path, "wb");

    if (fp == NULL) {
        return 0;
    }
    if (fwrite(content, 1, len, fp) != len) {
        fclose(fp);
        return 0;
    }
    fclose(fp);
    return 1;
}

/* ===== JSON parser tests ===== */

static void test_json_parse_valid(void)
{
    const char *json = "{\"a\": 42, \"b\": \"hello\", \"c\": true, \"d\": null, "
                       "\"e\": [1, 2, 3]}";
    lis_json_value root;
    const lis_json_value *val;

    expect_status("json_valid_parse",
                  lis_json_parse(json, strlen(json), &root), LIS_STATUS_OK);

    val = lis_json_object_get(&root, "a");
    if (val != NULL && val->type == LIS_JSON_NUMBER) {
        expect_size("json_valid_a", (size_t)val->as.number, 42);
    } else {
        fprintf(stderr, "FAIL: json_valid_a: missing or wrong type\n");
        ++g_fail;
    }

    val = lis_json_object_get(&root, "b");
    if (val != NULL && val->type == LIS_JSON_STRING) {
        expect_bytes("json_valid_b", val->as.string.data, val->as.string.len,
                     "hello", 5);
    } else {
        fprintf(stderr, "FAIL: json_valid_b: missing or wrong type\n");
        ++g_fail;
    }

    val = lis_json_object_get(&root, "c");
    if (val != NULL && val->type == LIS_JSON_BOOL) {
        expect_size("json_valid_c", (size_t)val->as.boolean, 1);
    } else {
        fprintf(stderr, "FAIL: json_valid_c: missing or wrong type\n");
        ++g_fail;
    }

    val = lis_json_object_get(&root, "d");
    if (val != NULL) {
        expect_size("json_valid_d_type", (size_t)val->type,
                    (size_t)LIS_JSON_NULL);
    } else {
        fprintf(stderr, "FAIL: json_valid_d: missing\n");
        ++g_fail;
    }

    val = lis_json_object_get(&root, "e");
    if (val != NULL && val->type == LIS_JSON_ARRAY) {
        expect_size("json_valid_e_count", val->as.array.count, 3);
    } else {
        fprintf(stderr, "FAIL: json_valid_e: missing or wrong type\n");
        ++g_fail;
    }

    lis_json_destroy(&root);
}

static void test_json_parse_malformed(void)
{
    lis_json_value root;

    expect_status("json_malformed_empty",
                  lis_json_parse("", 0, &root), LIS_STATUS_FORMAT);
    expect_status("json_malformed_brace",
                  lis_json_parse("{", 1, &root), LIS_STATUS_FORMAT);
    expect_status("json_malformed_trailing",
                  lis_json_parse("42 extra", 8, &root), LIS_STATUS_FORMAT);
    expect_status("json_malformed_null_text",
                  lis_json_parse(NULL, 5, &root), LIS_STATUS_INVALID_ARGUMENT);
}

static void test_json_parse_string_escapes(void)
{
    /* Test \n, \t, \", \\, \uXXXX */
    const char *json = "\"hello\\nworld\\t\\\"end\\\\\"";
    lis_json_value root;

    expect_status("json_escape_parse",
                  lis_json_parse(json, strlen(json), &root), LIS_STATUS_OK);
    if (root.type == LIS_JSON_STRING) {
        expect_bytes("json_escape_val", root.as.string.data,
                     root.as.string.len,
                     "hello\nworld\t\"end\\", 17);
    } else {
        fprintf(stderr, "FAIL: json_escape_val: not string\n");
        ++g_fail;
    }
    lis_json_destroy(&root);
}

static void test_json_parse_unicode_escape(void)
{
    /* \u0041 = 'A' */
    const char *json = "\"\\u0041\"";
    lis_json_value root;

    expect_status("json_unicode_parse",
                  lis_json_parse(json, strlen(json), &root), LIS_STATUS_OK);
    if (root.type == LIS_JSON_STRING) {
        expect_bytes("json_unicode_val", root.as.string.data,
                     root.as.string.len, "A", 1);
    } else {
        fprintf(stderr, "FAIL: json_unicode_val: not string\n");
        ++g_fail;
    }
    lis_json_destroy(&root);
}

static void test_json_nested(void)
{
    const char *json = "{\"model\": {\"type\": \"BPE\", \"inner\": [1]}}";
    lis_json_value root;
    const lis_json_value *model;
    const lis_json_value *type_val;

    expect_status("json_nested_parse",
                  lis_json_parse(json, strlen(json), &root), LIS_STATUS_OK);

    model = lis_json_object_get(&root, "model");
    if (model != NULL && model->type == LIS_JSON_OBJECT) {
        type_val = lis_json_object_get(model, "type");
        if (type_val != NULL && type_val->type == LIS_JSON_STRING) {
            expect_bytes("json_nested_type", type_val->as.string.data,
                         type_val->as.string.len, "BPE", 3);
        } else {
            fprintf(stderr, "FAIL: json_nested_type: missing\n");
            ++g_fail;
        }
    } else {
        fprintf(stderr, "FAIL: json_nested_model: missing\n");
        ++g_fail;
    }
    lis_json_destroy(&root);
}

/* ===== HF import tests ===== */

/*
 * Build a minimal valid HF tokenizer.json with a small BPE vocabulary.
 * Uses the GPT-2 byte-to-unicode encoding for byte values.
 *
 * Vocab: 4 single-byte tokens + 1 merged token
 *   "!" (byte 0x21) -> ID 0
 *   "a" (byte 0x61) -> ID 1    (codepoint 97, direct-mapped)
 *   "b" (byte 0x62) -> ID 2    (codepoint 98, direct-mapped)
 *   "ab" -> ID 3
 *
 * Merge: "a b" -> "ab" (rank 0)
 */
static const char *g_minimal_hf_json =
    "{\n"
    "  \"model\": {\n"
    "    \"type\": \"BPE\",\n"
    "    \"vocab\": {\n"
    "      \"!\": 0,\n"
    "      \"a\": 1,\n"
    "      \"b\": 2,\n"
    "      \"ab\": 3\n"
    "    },\n"
    "    \"merges\": [\n"
    "      \"a b\"\n"
    "    ]\n"
    "  }\n"
    "}\n";

static void test_hf_import_valid_bpe(void)
{
    const char *path = "/tmp/lis_test_hf_valid.json";
    lis_tokenizer tok;

    if (!write_file(path, g_minimal_hf_json, strlen(g_minimal_hf_json))) {
        fprintf(stderr, "FAIL: hf_valid_bpe: could not write test file\n");
        ++g_fail;
        return;
    }

    expect_status("hf_valid_load",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_OK);

    expect_size("hf_valid_vocab_size", tok.vocab_size, 4);

    /* Token 0: "!" = byte 0x21 */
    expect_size("hf_valid_tok0_len", tok.token_lens[0], 1);
    if (tok.token_bytes[0] != NULL) {
        expect_size("hf_valid_tok0_byte", (size_t)(unsigned char)tok.token_bytes[0][0], 0x21);
    }

    /* Token 1: "a" = byte 0x61 */
    expect_size("hf_valid_tok1_len", tok.token_lens[1], 1);
    if (tok.token_bytes[1] != NULL) {
        expect_bytes("hf_valid_tok1", tok.token_bytes[1], tok.token_lens[1],
                     "a", 1);
    }

    /* Token 3: "ab" = bytes 0x61 0x62 */
    expect_size("hf_valid_tok3_len", tok.token_lens[3], 2);
    if (tok.token_bytes[3] != NULL) {
        expect_bytes("hf_valid_tok3", tok.token_bytes[3], tok.token_lens[3],
                     "ab", 2);
    }

    /* Verify merge: (1,2) -> 3 exists */
    {
        size_t rank = 0;
        size_t result = 0;

        expect_status("hf_valid_merge_lookup",
                      lis_merge_table_lookup(&tok.merges, 1, 2,
                                             &rank, &result),
                      LIS_STATUS_OK);
        expect_size("hf_valid_merge_result", result, 3);
        expect_size("hf_valid_merge_rank", rank, 0);
    }

    /* Verify byte_to_token for 'a' (0x61) */
    expect_size("hf_valid_byte_lookup_a_valid",
                (size_t)tok.byte_to_token_valid[0x61], 1);
    expect_size("hf_valid_byte_lookup_a_id",
                tok.byte_to_token[0x61], 1);

    lis_tokenizer_destroy(&tok);
    remove(path);
}

static void test_hf_import_unsupported_type(void)
{
    const char *path = "/tmp/lis_test_hf_unigram.json";
    const char *json =
        "{\"model\": {\"type\": \"Unigram\", \"vocab\": {}, \"merges\": []}}";
    lis_tokenizer tok;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_unsupported_type: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_unsupported_type",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_UNSUPPORTED);
    remove(path);
}

static void test_hf_import_missing_model(void)
{
    const char *path = "/tmp/lis_test_hf_nomodel.json";
    const char *json = "{\"version\": \"1.0\"}";
    lis_tokenizer tok;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_missing_model: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_missing_model",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_FORMAT);
    remove(path);
}

static void test_hf_import_missing_vocab(void)
{
    const char *path = "/tmp/lis_test_hf_novocab.json";
    const char *json =
        "{\"model\": {\"type\": \"BPE\", \"merges\": []}}";
    lis_tokenizer tok;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_missing_vocab: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_missing_vocab",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_FORMAT);
    remove(path);
}

static void test_hf_import_missing_merges(void)
{
    const char *path = "/tmp/lis_test_hf_nomerges.json";
    const char *json =
        "{\"model\": {\"type\": \"BPE\", \"vocab\": {\"a\": 0}}}";
    lis_tokenizer tok;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_missing_merges: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_missing_merges",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_FORMAT);
    remove(path);
}

static void test_hf_import_bad_merge_token(void)
{
    const char *path = "/tmp/lis_test_hf_badmerge.json";
    /* Merge references "c" which is not in vocab */
    const char *json =
        "{\"model\": {\"type\": \"BPE\", "
        "\"vocab\": {\"a\": 0, \"b\": 1, \"ab\": 2}, "
        "\"merges\": [\"a c\"]}}";
    lis_tokenizer tok;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_bad_merge_token: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_bad_merge_token",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_FORMAT);
    remove(path);
}

static void test_hf_import_io_error(void)
{
    lis_tokenizer tok;

    expect_status("hf_io_error",
                  lis_hf_tokenizer_load("/tmp/lis_nonexistent_file.json",
                                        &tok),
                  LIS_STATUS_IO);
}

static void test_hf_import_null_args(void)
{
    lis_tokenizer tok;

    expect_status("hf_null_path",
                  lis_hf_tokenizer_load(NULL, &tok),
                  LIS_STATUS_INVALID_ARGUMENT);
    expect_status("hf_null_out",
                  lis_hf_tokenizer_load("/tmp/dummy", NULL),
                  LIS_STATUS_INVALID_ARGUMENT);
}

/* ===== Byte-to-unicode mapping tests ===== */

/*
 * Test that indirect-mapped bytes are correctly reversed.
 * Byte 0 maps to codepoint 256, which in UTF-8 is \xC4\x80 (Ā).
 * Byte 10 (\n) maps to codepoint 266, which in UTF-8 is \xC4\x8A.
 */
static void test_hf_import_indirect_bytes(void)
{
    const char *path = "/tmp/lis_test_hf_indirect.json";
    lis_tokenizer tok;
    /*
     * Vocab has one token: the UTF-8 encoding of codepoint 256 (Ā) -> ID 0
     * Codepoint 256 = byte 0 in the GPT-2 mapping.
     */
    const char *json =
        "{\"model\": {\"type\": \"BPE\", "
        "\"vocab\": {\"\xC4\x80\": 0}, "
        "\"merges\": []}}";

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_indirect_bytes: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_indirect_load",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_OK);

    expect_size("hf_indirect_vocab_size", tok.vocab_size, 1);
    expect_size("hf_indirect_tok0_len", tok.token_lens[0], 1);
    if (tok.token_bytes[0] != NULL) {
        /* Should decode to byte 0 */
        expect_size("hf_indirect_tok0_byte",
                    (size_t)(unsigned char)tok.token_bytes[0][0], 0);
    }

    lis_tokenizer_destroy(&tok);
    remove(path);
}

/* ===== Round-trip test: HF import -> encode -> decode ===== */

static void test_hf_import_roundtrip(void)
{
    const char *path = "/tmp/lis_test_hf_roundtrip.json";
    lis_tokenizer tok;
    size_t *ids = NULL;
    size_t count = 0;
    char *decoded = NULL;
    size_t decoded_len = 0;

    if (!write_file(path, g_minimal_hf_json, strlen(g_minimal_hf_json))) {
        fprintf(stderr, "FAIL: hf_roundtrip: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_roundtrip_load",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_OK);

    /* Encode "ab" — should merge (a,b)->ab, producing [3] */
    expect_status("hf_roundtrip_encode",
                  lis_tokenizer_encode(&tok, "ab", 2, &ids, &count),
                  LIS_STATUS_OK);
    expect_size("hf_roundtrip_encode_count", count, 1);
    if (count == 1) {
        expect_size("hf_roundtrip_encode_id", ids[0], 3);
    }

    /* Decode [3] back to "ab" */
    if (ids != NULL) {
        expect_status("hf_roundtrip_decode",
                      lis_tokenizer_decode(&tok, ids, count,
                                           &decoded, &decoded_len),
                      LIS_STATUS_OK);
        expect_bytes("hf_roundtrip_decoded", decoded, decoded_len, "ab", 2);
        free(decoded);
    }

    free(ids);
    lis_tokenizer_destroy(&tok);
    remove(path);
}

static void test_hf_import_added_special_token(void)
{
    const char *path = "/tmp/lis_test_hf_added_special.json";
    const char *json =
        "{\"added_tokens\":[{\"id\":5,\"content\":\"<x>\",\"special\":true}],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}";
    lis_tokenizer tok;
    size_t *ids = NULL;
    size_t count = 0;
    char *decoded = NULL;
    size_t decoded_len = 0;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_added_special: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_added_special_load",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_OK);
    expect_size("hf_added_special_vocab_size", tok.vocab_size, 6);
    expect_size("hf_added_special_count", tok.special_token_count, 1);
    expect_status("hf_added_special_encode",
                  lis_tokenizer_encode(&tok, "<x>", 3, &ids, &count),
                  LIS_STATUS_OK);
    expect_size("hf_added_special_encode_count", count, 1);
    if (count == 1) {
        expect_size("hf_added_special_encode_id", ids[0], 5);
    }
    expect_status("hf_added_special_decode",
                  lis_tokenizer_decode(&tok, ids, count, &decoded,
                                       &decoded_len),
                  LIS_STATUS_OK);
    expect_bytes("hf_added_special_decoded", decoded, decoded_len, "<x>", 3);
    free(decoded);
    free(ids);
    lis_tokenizer_destroy(&tok);
    remove(path);
}

static void test_hf_import_array_merges(void)
{
    const char *path = "/tmp/lis_test_hf_array_merges.json";
    lis_tokenizer tok;
    /* Same vocab as g_minimal_hf_json, but merges use array format */
    const char *json =
        "{\n"
        "  \"model\": {\n"
        "    \"type\": \"BPE\",\n"
        "    \"vocab\": {\n"
        "      \"!\": 0,\n"
        "      \"a\": 1,\n"
        "      \"b\": 2,\n"
        "      \"ab\": 3\n"
        "    },\n"
        "    \"merges\": [\n"
        "      [\"a\", \"b\"]\n"
        "    ]\n"
        "  }\n"
        "}\n";
    size_t *ids = NULL;
    size_t count = 0;
    char *decoded = NULL;
    size_t decoded_len = 0;

    if (!write_file(path, json, strlen(json))) {
        fprintf(stderr, "FAIL: hf_array_merges: write error\n");
        ++g_fail;
        return;
    }

    expect_status("hf_array_merges_load",
                  lis_hf_tokenizer_load(path, &tok), LIS_STATUS_OK);
    expect_size("hf_array_merges_vocab_size", tok.vocab_size, 4);

    /* Verify merge: (1,2) -> 3 exists */
    {
        size_t rank = 0;
        size_t result = 0;

        expect_status("hf_array_merges_lookup",
                      lis_merge_table_lookup(&tok.merges, 1, 2,
                                             &rank, &result),
                      LIS_STATUS_OK);
        expect_size("hf_array_merges_result", result, 3);
        expect_size("hf_array_merges_rank", rank, 0);
    }

    /* Round-trip encode and decode */
    expect_status("hf_array_merges_encode",
                  lis_tokenizer_encode(&tok, "ab", 2, &ids, &count),
                  LIS_STATUS_OK);
    expect_size("hf_array_merges_encode_count", count, 1);
    if (count == 1) {
        expect_size("hf_array_merges_encode_id", ids[0], 3);
    }

    if (ids != NULL) {
        expect_status("hf_array_merges_decode",
                      lis_tokenizer_decode(&tok, ids, count,
                                           &decoded, &decoded_len),
                      LIS_STATUS_OK);
        expect_bytes("hf_array_merges_decoded", decoded, decoded_len, "ab", 2);
        free(decoded);
    }
    free(ids);

    /* Also verify the legacy string format is still accepted */
    {
        const char *legacy_path = "/tmp/lis_test_hf_legacy.json";
        lis_tokenizer legacy_tok;

        if (write_file(legacy_path, g_minimal_hf_json,
                       strlen(g_minimal_hf_json))) {
            expect_status("hf_array_merges_legacy_load",
                          lis_hf_tokenizer_load(legacy_path, &legacy_tok),
                          LIS_STATUS_OK);
            expect_size("hf_array_merges_legacy_vocab_size",
                        legacy_tok.vocab_size, 4);
            {
                size_t rank = 0;
                size_t result = 0;
                expect_status("hf_array_merges_legacy_lookup",
                              lis_merge_table_lookup(&legacy_tok.merges, 1,
                                                     2, &rank, &result),
                              LIS_STATUS_OK);
                expect_size("hf_array_merges_legacy_result", result, 3);
            }
            lis_tokenizer_destroy(&legacy_tok);
            remove(legacy_path);
        } else {
            fprintf(stderr, "FAIL: hf_array_merges: legacy write error\n");
            ++g_fail;
        }
    }

    lis_tokenizer_destroy(&tok);
    remove(path);
}

/* ===== Main ===== */

/* ===== Text splitting tests ===== */

/* `expected` holds the pieces, each followed by '|'. */
static void expect_split(lis_split_rule rule, const char *text,
                         const char *expected)
{
    const size_t len = strlen(text);
    char actual[256];
    size_t used = 0;
    size_t offset = 0;

    while (offset < len) {
        const size_t piece = lis_split_next(rule, text + offset, len - offset);

        if (piece == 0 || piece > len - offset ||
            used + piece + 1U >= sizeof(actual)) {
            fprintf(stderr, "FAIL: split returned a bad length\n");
            ++g_fail;
            return;
        }
        memcpy(actual + used, text + offset, piece);
        used += piece;
        actual[used++] = '|';
        offset += piece;
    }
    expect_bytes(expected, actual, used, expected, strlen(expected));
}

static void test_split_boundaries(void)
{
    static const struct {
        const char *text;
        const char *expected;
    } shared[] = {
        { "Hello world", "Hello| world|" },
        { "    return", "   | return|" },
        { "a  b", "a| | b|" },
        { "a   ", "a|   |" },
        { " ", " |" },
        { "\t\tx", "\t|\tx|" },
        /* Whitespace runs end at their last newline. */
        { "a\n\n\nb", "a|\n\n\n|b|" },
        { "a \n \n b", "a| \n \n| b|" },
        { "a\r\n\tb", "a|\r\n|\tb|" },
        { "\n x", "\n| x|" },
        /* Symbols take one leading space and the newlines after them. */
        { "x == {};\n\ny", "x| ==| {};\n\n|y|" },
        { "a;\r\n\nb", "a|;\r\n\n|b|" },
        { "  !!", " | !!|" },
        { "\t!", "\t|!|" },
        { "_a-b", "_a|-b|" },
        /*
         * Contractions ignore case. In " 'tis" the space and quote are taken
         * as symbols first, so no contraction is left.
         */
        { "don't I'LL we'Ve", "don|'t| I|'LL| we|'Ve|" },
        { "I'LLx 'Rest", "I|'LL|x| '|Rest|" },
        { "'sx 'tis ''s", "'s|x| '|tis| ''|s|" },
        { "'\xC5\xBFx 'r 'v", "'\xC5\xBF|x| '|r| '|v|" },
        /* Korean, combining marks, an emoji, and wide spaces. */
        { "\xED\x95\x9C\xEA\xB8\x80 ab\xEA\xB0\x80",
          "\xED\x95\x9C\xEA\xB8\x80| ab\xEA\xB0\x80|" },
        { "e\xCC\x81x", "e|\xCC\x81x|" },
        { "a\xF0\x9F\x98\x80 b", "a|\xF0\x9F\x98\x80| b|" },
        { "a\xC2\xA0\xE3\x80\x80" "b", "a|\xC2\xA0|\xE3\x80\x80" "b|" },
    };
    size_t index;

    for (index = 0; index < sizeof(shared) / sizeof(shared[0]); ++index) {
        expect_split(LIS_SPLIT_LLAMA3, shared[index].text,
                     shared[index].expected);
        expect_split(LIS_SPLIT_QWEN3, shared[index].text,
                     shared[index].expected);
    }
    expect_split(LIS_SPLIT_LLAMA3, "in 2026", "in| |202|6|");
    expect_split(LIS_SPLIT_QWEN3, "in 2026", "in| |2|0|2|6|");
    expect_split(LIS_SPLIT_LLAMA3, "a1b\xC2\xBD\xD9\xA3" "45",
                 "a|1|b|\xC2\xBD\xD9\xA3" "4|5|");
    expect_split(LIS_SPLIT_NONE, "in 2026\n", "in 2026\n|");
}

static void test_split_text_check(void)
{
    static const struct {
        const char *text;
        lis_status expected;
    } cases[] = {
        { "", LIS_STATUS_OK },
        { "\xC3\xA9 \xEA\xB0\x81", LIS_STATUS_OK },
        /* e + acute, a letter with a singleton mapping, and jamo. */
        { "e\xCC\x81", LIS_STATUS_UNSUPPORTED },
        { "\xE2\x84\xAB", LIS_STATUS_UNSUPPORTED },
        { "\xE1\x84\x80\xE1\x85\xA1", LIS_STATUS_UNSUPPORTED },
        { "\xEA\xB0\x80\xE1\x86\xA8", LIS_STATUS_UNSUPPORTED },
        { "\xEA\xB0\x81\xE1\x86\xA8", LIS_STATUS_OK },
        /* U+00E2 U+0323 becomes U+1EAD through the plain "a". */
        { "\xC3\xA2\xCC\xA3", LIS_STATUS_UNSUPPORTED },
        /* U+00E1 U+0302: the acute stays in the way. */
        { "\xC3\xA1\xCC\x82", LIS_STATUS_OK },
        /* U+0061 U+0305 U+0301: the overline stays in the way. */
        { "a\xCC\x85\xCC\x81", LIS_STATUS_OK },
        /* Marks in the wrong order, and in the right order. */
        { "x\xCC\x81\xCC\xA3", LIS_STATUS_UNSUPPORTED },
        { "x\xCC\xA3\xCC\x81", LIS_STATUS_OK },
        /* Marks that could compose elsewhere: Hindi and Bengali. */
        { "\xE0\xA4\x9C\xE0\xA4\xBC", LIS_STATUS_OK },
        { "\xE0\xA6\x95\xE0\xA6\xBE", LIS_STATUS_OK },
        { "\xE0\xA7\x87\xE0\xA6\xBE", LIS_STATUS_UNSUPPORTED },
        /* Invalid UTF-8: stray, short, overlong, surrogate, too large. */
        { "a\x80", LIS_STATUS_FORMAT },
        { "a\xE2\x82", LIS_STATUS_FORMAT },
        { "\xC0\xAF", LIS_STATUS_FORMAT },
        { "\xED\xA0\x80", LIS_STATUS_FORMAT },
        { "\xF4\x90\x80\x80", LIS_STATUS_FORMAT },
        { "\xFF", LIS_STATUS_FORMAT },
    };
    size_t index;

    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const size_t len = strlen(cases[index].text);
        char label[64];

        snprintf(label, sizeof(label), "split_text_check case %zu", index);
        expect_status(label, lis_split_check_text(cases[index].text, len, 1),
                      cases[index].expected);
        expect_status(label, lis_split_check_text(cases[index].text, len, 0),
                      cases[index].expected == LIS_STATUS_FORMAT
                          ? LIS_STATUS_FORMAT
                          : LIS_STATUS_OK);
    }
}

#define SPLIT_PATH "/tmp/lis_test_hf_split.json"
#define REGEX_WITH(number) \
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|" \
    number "| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|" \
    "\\\\s+(?!\\\\S)|\\\\s+"
#define LLAMA3_REGEX REGEX_WITH("\\\\p{N}{1,3}")
#define QWEN3_REGEX REGEX_WITH("\\\\p{N}")
#define PRE(regex, split_rest, byte_rest) \
    "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\"," \
    "\"pattern\":{\"Regex\":\"" regex "\"}," split_rest "}," \
    "{\"type\":\"ByteLevel\"," byte_rest "}]}"
#define ISOLATED "\"behavior\":\"Isolated\",\"invert\":false"
#define BYTES(prefix, trim, use) \
    "\"add_prefix_space\":" prefix ",\"trim_offsets\":" trim \
    ",\"use_regex\":" use
#define LLAMA3_PRE PRE(LLAMA3_REGEX, ISOLATED, BYTES("false", "true", "false"))
#define QWEN3_PRE PRE(QWEN3_REGEX, ISOLATED, BYTES("false", "false", "false"))

/*
 * IDs: '2'=0 '0'=1 '6'=2 'a'=3 ' '=4 "20"=5 "26"=6 "202"=7 " a"=8 "aa"=9
 * "a "=10 "aaa"=11, and the added token "<x>"=12. No merge produces "202" or
 * "aaa", so only a whole-piece lookup finds them. "a " joins two pieces.
 */
static int write_split_tokenizer(const char *pre, const char *normalizer,
                                 const char *ignore_merges)
{
    char json[2048];
    const int written = snprintf(
        json, sizeof(json),
        "{%s%s%s%s\"added_tokens\":[{\"id\":12,\"content\":\"<x>\","
        "\"special\":false}],\"model\":{\"type\":\"BPE\",%s"
        "\"vocab\":{\"2\":0,\"0\":1,\"6\":2,\"a\":3,\"\\u0120\":4,\"20\":5,"
        "\"26\":6,\"202\":7,\"\\u0120a\":8,\"aa\":9,\"a\\u0120\":10,"
        "\"aaa\":11},\"merges\":[\"a \\u0120\",\"\\u0120 a\",\"2 0\","
        "\"2 6\",\"a a\"]}}",
        pre == NULL ? "" : "\"pre_tokenizer\":", pre == NULL ? "" : pre,
        pre == NULL ? "" : ",", normalizer, ignore_merges);

    return written > 0 && (size_t)written < sizeof(json) &&
           write_file(SPLIT_PATH, json, (size_t)written);
}

static void expect_ids(const char *label, const lis_tokenizer *tok,
                       const char *text, size_t text_len,
                       const size_t *expected, size_t expected_count)
{
    size_t *ids = NULL;
    size_t count = 0;

    expect_status(label,
                  lis_tokenizer_encode(tok, text, text_len, &ids, &count),
                  LIS_STATUS_OK);
    if (count == expected_count &&
        (count == 0 || memcmp(ids, expected, count * sizeof(*ids)) == 0)) {
        ++g_pass;
    } else {
        size_t index;

        fprintf(stderr, "FAIL: %s: got IDs", label);
        for (index = 0; index < count; ++index) {
            fprintf(stderr, " %zu", ids[index]);
        }
        fputc('\n', stderr);
        ++g_fail;
    }
    free(ids);
}

static void test_split_token_ids(void)
{
    static const struct {
        const char *label;
        const char *pre;
        const char *ignore_merges;
        const char *text;
        size_t count;
        size_t ids[8];
    } cases[] = {
        { "llama3 splits 202|6", LLAMA3_PRE, "", "2026", 3, { 5, 0, 2 } },
        { "llama3 whole piece", LLAMA3_PRE, "\"ignore_merges\":true,",
          "2026", 2, { 7, 2 } },
        { "qwen3 splits digits", QWEN3_PRE, "\"ignore_merges\":false,",
          "2026", 4, { 0, 1, 0, 2 } },
        { "no rule", NULL, "", "2026", 2, { 5, 6 } },
        { "null rule", "null", "\"ignore_merges\":null,", "2026", 2,
          { 5, 6 } },
        /* The best-ranked merge, "a ", crosses the piece boundary. */
        { "no merge across pieces", LLAMA3_PRE, "", "a a", 2, { 3, 8 } },
        { "merge without pieces", NULL, "", "a a", 2, { 10, 3 } },
        { "merges, not whole piece", QWEN3_PRE, "", "aaa", 2, { 9, 3 } },
        { "whole piece", QWEN3_PRE, "\"ignore_merges\":true,", "aaa", 1,
          { 11 } },
        /* Each side of an added token is split on its own. */
        { "added token", LLAMA3_PRE, "", "20<x>26 <x>a", 6,
          { 5, 12, 6, 4, 12, 3 } },
        { "added token is not a piece", NULL, "\"ignore_merges\":true,",
          "a<x>", 2, { 3, 12 } },
    };
    size_t index;

    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        lis_tokenizer tok;

        if (!write_split_tokenizer(cases[index].pre, "",
                                   cases[index].ignore_merges)) {
            fprintf(stderr, "FAIL: %s: write error\n", cases[index].label);
            ++g_fail;
            continue;
        }
        expect_status(cases[index].label,
                      lis_hf_tokenizer_load(SPLIT_PATH, &tok), LIS_STATUS_OK);
        expect_ids(cases[index].label, &tok, cases[index].text,
                   strlen(cases[index].text), cases[index].ids,
                   cases[index].count);
        lis_tokenizer_destroy(&tok);
    }
    remove(SPLIT_PATH);
}

static void test_split_rule_rejection(void)
{
    static const struct {
        const char *label;
        const char *pre;
        const char *normalizer;
        const char *ignore_merges;
        lis_status expected;
    } cases[] = {
        { "null fields", "null", "\"normalizer\":null,", "", LIS_STATUS_OK },
        { "nfc", QWEN3_PRE, "\"normalizer\":{\"type\":\"NFC\"},", "",
          LIS_STATUS_OK },
        { "one character off",
          PRE(REGEX_WITH("\\\\p{N}{1,2}"), ISOLATED,
              BYTES("false", "true", "false")), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "empty regex",
          PRE("", ISOLATED, BYTES("false", "true", "false")), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "prefix space",
          PRE(LLAMA3_REGEX, ISOLATED, BYTES("true", "true", "false")), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "byte-level regex",
          PRE(LLAMA3_REGEX, ISOLATED, BYTES("false", "true", "true")), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "other model's offsets",
          PRE(LLAMA3_REGEX, ISOLATED, BYTES("false", "false", "false")), "",
          "", LIS_STATUS_UNSUPPORTED },
        { "extra byte-level field",
          PRE(LLAMA3_REGEX, ISOLATED,
              BYTES("false", "true", "false") ",\"extra\":1"), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "behavior",
          PRE(LLAMA3_REGEX, "\"behavior\":\"Removed\",\"invert\":false",
              BYTES("false", "true", "false")), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "invert",
          PRE(LLAMA3_REGEX, "\"behavior\":\"Isolated\",\"invert\":true",
              BYTES("false", "true", "false")), "", "",
          LIS_STATUS_UNSUPPORTED },
        { "byte level alone",
          "{\"type\":\"ByteLevel\"," BYTES("false", "true", "true") "}", "",
          "", LIS_STATUS_UNSUPPORTED },
        { "wrong kind", "[]", "", "", LIS_STATUS_UNSUPPORTED },
        { "empty steps",
          "{\"type\":\"Sequence\",\"pretokenizers\":[]}", "", "",
          LIS_STATUS_UNSUPPORTED },
        { "nfkc", NULL, "\"normalizer\":{\"type\":\"NFKC\"},", "",
          LIS_STATUS_UNSUPPORTED },
        { "normalizer sequence", NULL,
          "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[]},", "",
          LIS_STATUS_UNSUPPORTED },
        { "ignore_merges kind", NULL, "", "\"ignore_merges\":1,",
          LIS_STATUS_FORMAT },
    };
    size_t index;

    for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        lis_tokenizer tok;

        if (!write_split_tokenizer(cases[index].pre, cases[index].normalizer,
                                   cases[index].ignore_merges)) {
            fprintf(stderr, "FAIL: %s: write error\n", cases[index].label);
            ++g_fail;
            continue;
        }
        expect_status(cases[index].label,
                      lis_hf_tokenizer_load(SPLIT_PATH, &tok),
                      cases[index].expected);
        lis_tokenizer_destroy(&tok);
    }

    /* A bad value inside an object; the leak check needs AddressSanitizer. */
    {
        static const char bad[] = "{\"model\":{\"type\":\"BPE\",\"vocab\":x}}";
        lis_tokenizer tok;

        if (write_file(SPLIT_PATH, bad, sizeof(bad) - 1U)) {
            expect_status("bad value in object",
                          lis_hf_tokenizer_load(SPLIT_PATH, &tok),
                          LIS_STATUS_FORMAT);
        }
    }

    /* Text that cannot be split or normalised is refused, not guessed at. */
    if (write_split_tokenizer(QWEN3_PRE, "\"normalizer\":{\"type\":\"NFC\"},",
                              "")) {
        lis_tokenizer tok;
        size_t *ids = NULL;
        size_t count = 0;

        expect_status("nfc load", lis_hf_tokenizer_load(SPLIT_PATH, &tok),
                      LIS_STATUS_OK);
        expect_status("non-NFC text",
                      lis_tokenizer_encode(&tok, "20<x>a\xCC\x81", 8, &ids,
                                           &count),
                      LIS_STATUS_UNSUPPORTED);
        expect_status("invalid UTF-8",
                      lis_tokenizer_encode(&tok, "20\xFF", 3, &ids, &count),
                      LIS_STATUS_FORMAT);
        expect_size("no IDs on failure", ids == NULL && count == 0, 1);
        lis_tokenizer_destroy(&tok);
    }
    remove(SPLIT_PATH);
}

/*
 * Compare with IDs recorded from the HuggingFace library. The tokenizer files
 * are not part of the repository, so their paths come from the environment.
 */
static void test_hf_reference_ids(void)
{
    static const struct {
        const char *variable;
        const hf_reference_case *cases;
        size_t count;
    } models[] = {
        { "LIS_TEST_LLAMA3_TOKENIZER", HF_LLAMA3_IDS,
          sizeof(HF_LLAMA3_IDS) / sizeof(HF_LLAMA3_IDS[0]) },
        { "LIS_TEST_QWEN3_TOKENIZER", HF_QWEN3_IDS,
          sizeof(HF_QWEN3_IDS) / sizeof(HF_QWEN3_IDS[0]) }
    };
    size_t model;
    size_t index;

    for (model = 0; model < sizeof(models) / sizeof(models[0]); ++model) {
        const char *path = getenv(models[model].variable);
        lis_tokenizer tok;
        lis_status status;

        if (path == NULL || path[0] == '\0') {
            printf("test_hf_import: %s is unset; reference IDs not checked\n",
                   models[model].variable);
            continue;
        }
        status = lis_hf_tokenizer_load(path, &tok);
        expect_status(models[model].variable, status, LIS_STATUS_OK);
        if (status != LIS_STATUS_OK) {
            continue;
        }
        for (index = 0; index < models[model].count; ++index) {
            const hf_reference_case *item = &models[model].cases[index];
            char label[96];

            snprintf(label, sizeof(label), "%s case %zu",
                     models[model].variable, index);
            expect_ids(label, &tok, item->text, item->text_len, item->ids,
                       item->count);
        }
        printf("test_hf_import: %s checked against %zu reference cases\n",
               models[model].variable, models[model].count);
        lis_tokenizer_destroy(&tok);
    }
}

int main(void)
{
    g_pass = 0;
    g_fail = 0;

    /* JSON parser tests */
    test_json_parse_valid();
    test_json_parse_malformed();
    test_json_parse_string_escapes();
    test_json_parse_unicode_escape();
    test_json_nested();

    /* HF import tests */
    test_hf_import_valid_bpe();
    test_hf_import_unsupported_type();
    test_hf_import_missing_model();
    test_hf_import_missing_vocab();
    test_hf_import_missing_merges();
    test_hf_import_bad_merge_token();
    test_hf_import_io_error();
    test_hf_import_null_args();
    test_hf_import_indirect_bytes();

    /* Round-trip test */
    test_hf_import_roundtrip();
    test_hf_import_added_special_token();
    test_hf_import_array_merges();

    /* Text splitting */
    test_split_boundaries();
    test_split_text_check();
    test_split_token_ids();
    test_split_rule_rejection();
    test_hf_reference_ids();

    printf("test_hf_import: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
