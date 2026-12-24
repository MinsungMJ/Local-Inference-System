#include "lis/loader.h"

#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * config.json is read with a small non-allocating scanner. Every lookup walks
 * the whole top-level object, so a value is only returned from well-formed
 * JSON, keys inside nested objects or strings are never matched, and a
 * repeated key is an error instead of a silent choice between two values.
 */
enum { LIS_CONFIG_MAX_DEPTH = 64 };

/* The text of one value; start is NULL when the member is absent. */
typedef struct {
    const char *start;
    const char *end;
} lis_json_slice;

static const char *lis_skip_ws(const char *cursor, const char *end)
{
    while (cursor < end && (*cursor == ' ' || *cursor == '\n' ||
                            *cursor == '\r' || *cursor == '\t')) {
        ++cursor;
    }

    return cursor;
}

static int lis_is_digit(const char *cursor, const char *end)
{
    return cursor < end && *cursor >= '0' && *cursor <= '9';
}

/* The scanners return the position after the element, or NULL if malformed. */
static const char *lis_scan_string(const char *cursor, const char *end)
{
    if (cursor >= end || *cursor != '"') {
        return NULL;
    }
    ++cursor;
    while (cursor < end && *cursor != '"') {
        if ((unsigned char)*cursor < 0x20U) {
            return NULL;
        }
        if (*cursor == '\\') {
            size_t digit;

            ++cursor;
            if (cursor >= end || *cursor == '\0' ||
                strchr("\"\\/bfnrtu", *cursor) == NULL) {
                return NULL;
            }
            for (digit = 0; *cursor == 'u' && digit < 4U; ++digit) {
                const char *hex = cursor + 1U + digit;

                if (hex >= end || *hex == '\0' ||
                    strchr("0123456789abcdefABCDEF", *hex) == NULL) {
                    return NULL;
                }
            }
            cursor += digit;
        }
        ++cursor;
    }
    return cursor < end ? cursor + 1 : NULL;
}

static const char *lis_scan_digits(const char *cursor, const char *end)
{
    if (!lis_is_digit(cursor, end)) {
        return NULL;
    }
    while (lis_is_digit(cursor, end)) {
        ++cursor;
    }
    return cursor;
}

static const char *lis_scan_number(const char *cursor, const char *end)
{
    if (cursor < end && *cursor == '-') {
        ++cursor;
    }
    if (cursor < end && *cursor == '0') {
        ++cursor;
        if (lis_is_digit(cursor, end)) {
            return NULL;
        }
    } else {
        cursor = lis_scan_digits(cursor, end);
    }
    if (cursor != NULL && cursor < end && *cursor == '.') {
        cursor = lis_scan_digits(cursor + 1, end);
    }
    if (cursor != NULL && cursor < end &&
        (*cursor == 'e' || *cursor == 'E')) {
        ++cursor;
        if (cursor < end && (*cursor == '+' || *cursor == '-')) {
            ++cursor;
        }
        cursor = lis_scan_digits(cursor, end);
    }
    return cursor;
}

static const char *lis_scan_literal(const char *cursor, const char *end,
                                    const char *literal)
{
    const size_t length = strlen(literal);

    return (size_t)(end - cursor) >= length &&
                   memcmp(cursor, literal, length) == 0
               ? cursor + length
               : NULL;
}

static const char *lis_scan_value(const char *cursor, const char *end,
                                  size_t depth);

/* Step over "key" and ':' to the start of the member's value. */
static const char *lis_scan_key(const char *cursor, const char *end)
{
    cursor = lis_scan_string(cursor, end);
    if (cursor == NULL) {
        return NULL;
    }
    cursor = lis_skip_ws(cursor, end);
    return cursor < end && *cursor == ':' ? lis_skip_ws(cursor + 1, end)
                                          : NULL;
}

static const char *lis_scan_container(const char *cursor, const char *end,
                                      size_t depth)
{
    const int is_object = *cursor == '{';
    const char close = is_object ? '}' : ']';

    if (depth >= LIS_CONFIG_MAX_DEPTH) {
        return NULL;
    }
    cursor = lis_skip_ws(cursor + 1, end);
    if (cursor < end && *cursor == close) {
        return cursor + 1;
    }
    for (;;) {
        if (is_object) {
            cursor = lis_scan_key(cursor, end);
            if (cursor == NULL) {
                return NULL;
            }
        }
        cursor = lis_scan_value(cursor, end, depth + 1U);
        if (cursor == NULL) {
            return NULL;
        }
        cursor = lis_skip_ws(cursor, end);
        if (cursor < end && *cursor == close) {
            return cursor + 1;
        }
        if (cursor >= end || *cursor != ',') {
            return NULL;
        }
        cursor = lis_skip_ws(cursor + 1, end);
    }
}

static const char *lis_scan_value(const char *cursor, const char *end,
                                  size_t depth)
{
    if (cursor >= end) {
        return NULL;
    }
    switch (*cursor) {
    case '"':
        return lis_scan_string(cursor, end);
    case '{':
    case '[':
        return lis_scan_container(cursor, end, depth);
    case 't':
        return lis_scan_literal(cursor, end, "true");
    case 'f':
        return lis_scan_literal(cursor, end, "false");
    case 'n':
        return lis_scan_literal(cursor, end, "null");
    default:
        return lis_scan_number(cursor, end);
    }
}

/* Find a top-level member. Absence is not an error here. */
static lis_status lis_config_find(const char *json, const char *end,
                                  const char *key, lis_json_slice *out)
{
    const size_t key_length = strlen(key);
    const char *cursor = lis_skip_ws(json, end);

    out->start = NULL;
    out->end = NULL;
    if (cursor >= end || *cursor != '{') {
        return LIS_STATUS_FORMAT;
    }
    cursor = lis_skip_ws(cursor + 1, end);
    if (cursor < end && *cursor == '}') {
        return lis_skip_ws(cursor + 1, end) == end ? LIS_STATUS_OK
                                                   : LIS_STATUS_FORMAT;
    }
    for (;;) {
        const char *name = cursor;
        const char *name_end = lis_scan_string(cursor, end);
        const char *value = lis_scan_key(cursor, end);

        cursor = value == NULL ? NULL : lis_scan_value(value, end, 1U);
        if (cursor == NULL) {
            return LIS_STATUS_FORMAT;
        }
        /* An escaped spelling of a known key must not go unnoticed. */
        if (memchr(name, '\\', (size_t)(name_end - name)) != NULL) {
            return LIS_STATUS_FORMAT;
        }
        if ((size_t)(name_end - name) == key_length + 2U &&
            memcmp(name + 1, key, key_length) == 0) {
            if (out->start != NULL) {
                return LIS_STATUS_FORMAT;
            }
            out->start = value;
            out->end = cursor;
        }
        cursor = lis_skip_ws(cursor, end);
        if (cursor < end && *cursor == '}') {
            return lis_skip_ws(cursor + 1, end) == end ? LIS_STATUS_OK
                                                       : LIS_STATUS_FORMAT;
        }
        if (cursor >= end || *cursor != ',') {
            return LIS_STATUS_FORMAT;
        }
        cursor = lis_skip_ws(cursor + 1, end);
    }
}

static lis_status lis_config_require(const char *json, const char *end,
                                     const char *key, lis_json_slice *out)
{
    const lis_status status = lis_config_find(json, end, key, out);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    return out->start == NULL ? LIS_STATUS_FORMAT : LIS_STATUS_OK;
}

static int lis_slice_is(lis_json_slice slice, const char *text)
{
    const size_t length = strlen(text);

    return (size_t)(slice.end - slice.start) == length &&
           memcmp(slice.start, text, length) == 0;
}

/* Integers are read digit by digit, never through a double. */
static lis_status lis_slice_to_size(lis_json_slice slice, size_t *out)
{
    const char *cursor;
    size_t value = 0;

    if (lis_scan_digits(slice.start, slice.end) != slice.end) {
        return LIS_STATUS_FORMAT;
    }
    for (cursor = slice.start; cursor < slice.end; ++cursor) {
        const size_t digit = (size_t)(*cursor - '0');

        if (value > (SIZE_MAX - digit) / 10U) {
            return LIS_STATUS_OVERFLOW;
        }
        value = value * 10U + digit;
    }
    *out = value;
    return LIS_STATUS_OK;
}

static lis_status lis_parse_json_size_field(const char *json, const char *end,
                                            const char *key, size_t *out)
{
    lis_json_slice value;
    const lis_status status = lis_config_require(json, end, key, &value);

    return status == LIS_STATUS_OK ? lis_slice_to_size(value, out) : status;
}

static lis_status lis_parse_optional_json_size_field(const char *json,
                                                     const char *end,
                                                     const char *key,
                                                     size_t *out,
                                                     int *out_present)
{
    lis_json_slice value;
    const lis_status status = lis_config_find(json, end, key, &value);

    *out_present = status == LIS_STATUS_OK && value.start != NULL;
    return *out_present ? lis_slice_to_size(value, out) : status;
}

/* Reject numbers whose magnitude does not fit in FP32. */
static lis_status lis_parse_optional_json_float_field(const char *json,
                                                      const char *end,
                                                      const char *key,
                                                      float *out,
                                                      int *out_present)
{
    char number[64];
    double parsed;
    size_t length;
    lis_json_slice value;
    const lis_status status = lis_config_find(json, end, key, &value);

    *out_present = status == LIS_STATUS_OK && value.start != NULL;
    if (!*out_present) {
        return status;
    }
    length = (size_t)(value.end - value.start);
    if (lis_scan_number(value.start, value.end) != value.end ||
        length >= sizeof(number)) {
        return LIS_STATUS_FORMAT;
    }
    memcpy(number, value.start, length);
    number[length] = '\0';
    parsed = strtod(number, NULL);
    if (parsed > FLT_MAX || parsed < -FLT_MAX) {
        return LIS_STATUS_OVERFLOW;
    }
    *out = (float)parsed;
    return LIS_STATUS_OK;
}

static lis_status lis_parse_json_float_field(const char *json, const char *end,
                                             const char *key, float *out)
{
    int present = 0;
    const lis_status status = lis_parse_optional_json_float_field(
        json, end, key, out, &present);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    return present ? LIS_STATUS_OK : LIS_STATUS_FORMAT;
}

/*
 * Return the text between the quotes of a string member. Escapes are refused:
 * none of the accepted values needs one.
 */
static lis_status lis_config_find_string(const char *json, const char *end,
                                         const char *key, lis_json_slice *out)
{
    const lis_status status = lis_config_find(json, end, key, out);

    if (status != LIS_STATUS_OK || out->start == NULL) {
        return status;
    }
    if (*out->start != '"' ||
        memchr(out->start, '\\', (size_t)(out->end - out->start)) != NULL) {
        return LIS_STATUS_FORMAT;
    }
    ++out->start;
    --out->end;
    return LIS_STATUS_OK;
}

static lis_status lis_config_require_string(const char *json, const char *end,
                                            const char *key,
                                            lis_json_slice *out)
{
    const lis_status status = lis_config_find_string(json, end, key, out);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    return out->start == NULL ? LIS_STATUS_FORMAT : LIS_STATUS_OK;
}

static lis_status lis_parse_optional_json_bool_field(const char *json,
                                                     const char *end,
                                                     const char *key,
                                                     int *out,
                                                     int *out_present)
{
    lis_json_slice value;
    const lis_status status = lis_config_find(json, end, key, &value);

    *out_present = status == LIS_STATUS_OK && value.start != NULL;
    if (!*out_present) {
        return status;
    }
    *out = lis_slice_is(value, "true");
    return *out || lis_slice_is(value, "false") ? LIS_STATUS_OK
                                                : LIS_STATUS_FORMAT;
}

/* Accept only a one-element array holding the expected string. */
static lis_status lis_parse_json_single_string_array_field(const char *json,
                                                           const char *end,
                                                           const char *key,
                                                           const char *expected)
{
    lis_json_slice value;
    lis_json_slice item;
    const lis_status status = lis_config_require(json, end, key, &value);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (*value.start != '[') {
        return LIS_STATUS_FORMAT;
    }
    item.start = lis_skip_ws(value.start + 1, value.end);
    item.end = lis_scan_string(item.start, value.end);
    if (item.end == NULL ||
        lis_skip_ws(item.end, value.end) != value.end - 1) {
        return LIS_STATUS_FORMAT;
    }
    ++item.start;
    --item.end;
    return lis_slice_is(item, expected) ? LIS_STATUS_OK
                                        : LIS_STATUS_UNSUPPORTED_FORMAT;
}

/*
 * RoPE / rope-scaling boundary validator, shared by both families.
 *   - rope_scaling, rope_parameters: absent or null; anything else (including
 *     {}, {"type":"linear"}, {"rope_type":"llama3"}) is UNSUPPORTED
 *   - rope_type: absent or "default"; any other string is UNSUPPORTED
 */
static lis_status lis_validate_plain_rope_config(const char *json,
                                                  const char *end)
{
    static const char *const null_only[] = { "rope_scaling",
                                             "rope_parameters" };
    lis_json_slice value;
    size_t index;
    lis_status status;

    for (index = 0; index < sizeof(null_only) / sizeof(null_only[0]);
         ++index) {
        status = lis_config_find(json, end, null_only[index], &value);
        if (status != LIS_STATUS_OK) {
            return status;
        }
        if (value.start != NULL && !lis_slice_is(value, "null")) {
            return LIS_STATUS_UNSUPPORTED;
        }
    }
    status = lis_config_find_string(json, end, "rope_type", &value);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    return value.start == NULL || lis_slice_is(value, "default")
               ? LIS_STATUS_OK
               : LIS_STATUS_UNSUPPORTED;
}

/*
 * Llama settings that would need code LIS does not have. HuggingFace treats
 * an omitted member as the plain variant, so only an explicit request for
 * another variant is refused.
 */
static lis_status lis_validate_llama_semantics(const char *json,
                                               const char *end)
{
    static const char *const must_be_false[] = {
        "attention_bias", "mlp_bias", "use_sliding_window"
    };
    lis_json_slice value;
    size_t index;
    lis_status status = lis_config_find_string(json, end, "hidden_act",
                                               &value);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (value.start != NULL && !lis_slice_is(value, "silu")) {
        return LIS_STATUS_UNSUPPORTED;
    }
    for (index = 0; index < sizeof(must_be_false) / sizeof(must_be_false[0]);
         ++index) {
        int enabled = 0;
        int present = 0;

        status = lis_parse_optional_json_bool_field(
            json, end, must_be_false[index], &enabled, &present);
        if (status != LIS_STATUS_OK) {
            return status;
        }
        if (enabled) {
            return LIS_STATUS_UNSUPPORTED;
        }
    }
    status = lis_config_find(json, end, "sliding_window", &value);
    if (status != LIS_STATUS_OK || value.start == NULL ||
        lis_slice_is(value, "null")) {
        return status;
    }
    return lis_scan_number(value.start, value.end) == value.end
               ? LIS_STATUS_UNSUPPORTED
               : LIS_STATUS_FORMAT;
}

static lis_status lis_parse_optional_json_eos_field(const char *json,
                                                    const char *end,
                                                    lis_model_config *config)
{
    lis_json_slice value;
    lis_json_slice item;
    lis_status status = lis_config_find(json, end, "eos_token_id", &value);

    if (status != LIS_STATUS_OK || value.start == NULL) {
        return status;
    }
    if (*value.start != '[') {
        status = lis_slice_to_size(value, &config->eos_token_ids[0]);
        config->eos_token_count = status == LIS_STATUS_OK ? 1U : 0U;
        return status;
    }
    /* The array is already known to be well formed. */
    item.start = lis_skip_ws(value.start + 1, value.end);
    if (*item.start == ']') {
        return LIS_STATUS_FORMAT;
    }
    for (;;) {
        if (config->eos_token_count >= LIS_MODEL_MAX_EOS_TOKENS) {
            return LIS_STATUS_LIMIT_EXCEEDED;
        }
        item.end = lis_scan_value(item.start, value.end, 1U);
        status = lis_slice_to_size(
            item, &config->eos_token_ids[config->eos_token_count]);
        if (status != LIS_STATUS_OK) {
            return status;
        }
        ++config->eos_token_count;
        item.start = lis_skip_ws(item.end, value.end);
        if (*item.start == ']') {
            return LIS_STATUS_OK;
        }
        item.start = lis_skip_ws(item.start + 1, value.end);
    }
}

static lis_status lis_parse_dtype_field(const char *json, const char *end,
                                        lis_dtype *out_dtype)
{
    lis_json_slice name;
    const lis_status status = lis_config_require_string(json, end,
                                                        "torch_dtype", &name);

    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (lis_slice_is(name, "float32") || lis_slice_is(name, "f32")) {
        *out_dtype = LIS_DTYPE_F32;
    } else if (lis_slice_is(name, "float16") || lis_slice_is(name, "f16")) {
        *out_dtype = LIS_DTYPE_F16;
    } else if (lis_slice_is(name, "bfloat16") || lis_slice_is(name, "bf16")) {
        *out_dtype = LIS_DTYPE_BF16;
    } else {
        return LIS_STATUS_UNSUPPORTED_DTYPE;
    }
    return LIS_STATUS_OK;
}

lis_status lis_loader_parse_llama3_config_json(const char *json,
                                               size_t json_len,
                                               lis_model_metadata *out_metadata)
{
    const char *end = NULL;
    lis_json_slice model_type;
    size_t trained_context = 0;
    int has_kv_heads = 0;
    int has_head_dim = 0;
    int has_tie_word_embeddings = 0;
    int has_rms_norm_eps = 0;
    lis_model_config config = { 0 };
    lis_model_metadata metadata = { 0 };
    lis_status status;

    if (json == NULL || json_len == 0 || out_metadata == NULL) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }

    end = json + json_len;
    status = lis_config_require_string(json, end, "model_type", &model_type);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!lis_slice_is(model_type, "llama") &&
        !lis_slice_is(model_type, "llama3")) {
        return LIS_STATUS_UNSUPPORTED_FORMAT;
    }

    status = lis_validate_plain_rope_config(json, end);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_validate_llama_semantics(json, end);
    if (status != LIS_STATUS_OK) {
        return status;
    }

    config.family = LIS_MODEL_FAMILY_LLAMA3_DECODER;
    status = lis_parse_json_size_field(json, end, "num_hidden_layers",
                                       &config.layer_count);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "hidden_size",
                                       &config.hidden_size);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "intermediate_size",
                                       &config.intermediate_size);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "num_attention_heads",
                                       &config.attention_head_count);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_optional_json_size_field(json, end,
                                               "num_key_value_heads",
                                               &config.kv_head_count,
                                               &has_kv_heads);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!has_kv_heads) {
        config.kv_head_count = config.attention_head_count;
    }
    status = lis_parse_optional_json_size_field(json, end, "head_dim",
                                               &config.head_dim,
                                               &has_head_dim);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!has_head_dim) {
        if (config.attention_head_count == 0 ||
            config.hidden_size % config.attention_head_count != 0) {
            return LIS_STATUS_FORMAT;
        }
        config.head_dim = config.hidden_size / config.attention_head_count;
    }
    status = lis_parse_json_size_field(json, end, "vocab_size",
                                       &config.vocab_size);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_float_field(json, end, "rope_theta",
                                        &config.rope_theta);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_optional_json_float_field(json, end,
                                                "rms_norm_eps",
                                                &config.rms_norm_eps,
                                                &has_rms_norm_eps);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!has_rms_norm_eps) {
        config.rms_norm_eps = LIS_DEFAULT_RMS_NORM_EPS;
    }
    status = lis_parse_dtype_field(json, end, &config.weight_dtype);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "max_position_embeddings",
                                       &trained_context);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_optional_json_bool_field(json, end,
                                               "tie_word_embeddings",
                                               &config.tie_word_embeddings,
                                               &has_tie_word_embeddings);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    (void)has_tie_word_embeddings;
    status = lis_parse_optional_json_eos_field(json, end, &config);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    config.context = lis_context_window_policy_default(trained_context,
                                                       trained_context);

    metadata.config = config;
    metadata.support = lis_model_support_envelope_default();

    status = lis_model_metadata_validate(&metadata);
    if (status != LIS_STATUS_OK) {
        return status;
    }

    *out_metadata = metadata;
    return LIS_STATUS_OK;
}

lis_status lis_loader_parse_qwen3_config_json(const char *json,
                                              size_t json_len,
                                              lis_model_metadata *out_metadata)
{
    const char *end = NULL;
    lis_json_slice model_type;
    lis_json_slice hidden_act;
    size_t trained_context = 0;
    int has_tie_word_embeddings = 0;
    int attention_bias = 0;
    int has_attention_bias = 0;
    int use_sliding_window = 0;
    int has_use_sliding_window = 0;
    lis_model_config config = { 0 };
    lis_model_metadata metadata = { 0 };
    lis_status status;

    if (json == NULL || json_len == 0 || out_metadata == NULL) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }

    end = json + json_len;
    status = lis_config_require_string(json, end, "model_type", &model_type);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!lis_slice_is(model_type, "qwen3")) {
        return LIS_STATUS_UNSUPPORTED_FORMAT;
    }
    status = lis_parse_json_single_string_array_field(
        json, end, "architectures", "Qwen3ForCausalLM");
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_validate_plain_rope_config(json, end);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_optional_json_bool_field(json, end,
                                               "attention_bias",
                                               &attention_bias,
                                               &has_attention_bias);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!has_attention_bias || attention_bias) {
        return LIS_STATUS_UNSUPPORTED;
    }
    status = lis_parse_optional_json_bool_field(json, end,
                                               "use_sliding_window",
                                               &use_sliding_window,
                                               &has_use_sliding_window);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!has_use_sliding_window || use_sliding_window) {
        return LIS_STATUS_UNSUPPORTED;
    }
    status = lis_config_require_string(json, end, "hidden_act", &hidden_act);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (!lis_slice_is(hidden_act, "silu")) {
        return LIS_STATUS_UNSUPPORTED;
    }

    config.family = LIS_MODEL_FAMILY_QWEN3_DENSE_DECODER;
    status = lis_parse_json_size_field(json, end, "num_hidden_layers",
                                       &config.layer_count);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "hidden_size",
                                       &config.hidden_size);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "intermediate_size",
                                       &config.intermediate_size);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "num_attention_heads",
                                       &config.attention_head_count);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "num_key_value_heads",
                                       &config.kv_head_count);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "head_dim",
                                       &config.head_dim);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_size_field(json, end, "vocab_size",
                                       &config.vocab_size);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_float_field(json, end, "rope_theta",
                                        &config.rope_theta);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_json_float_field(json, end, "rms_norm_eps",
                                        &config.rms_norm_eps);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_dtype_field(json, end, &config.weight_dtype);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (config.weight_dtype != LIS_DTYPE_BF16) {
        return LIS_STATUS_UNSUPPORTED_DTYPE;
    }
    status = lis_parse_json_size_field(json, end, "max_position_embeddings",
                                       &trained_context);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    status = lis_parse_optional_json_bool_field(json, end,
                                               "tie_word_embeddings",
                                               &config.tie_word_embeddings,
                                               &has_tie_word_embeddings);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    (void)has_tie_word_embeddings;
    status = lis_parse_optional_json_eos_field(json, end, &config);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    config.context = lis_context_window_policy_default(trained_context,
                                                       trained_context);

    metadata.config = config;
    metadata.support = lis_model_support_envelope_default();

    status = lis_model_metadata_validate(&metadata);
    if (status != LIS_STATUS_OK) {
        return status;
    }

    *out_metadata = metadata;
    return LIS_STATUS_OK;
}

lis_status lis_loader_parse_hf_config_json(const char *json,
                                           size_t json_len,
                                           lis_model_metadata *out_metadata)
{
    const char *end = NULL;
    lis_json_slice model_type;
    lis_status status;

    if (json == NULL || json_len == 0 || out_metadata == NULL) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }
    end = json + json_len;
    status = lis_config_require_string(json, end, "model_type", &model_type);
    if (status != LIS_STATUS_OK) {
        return status;
    }
    if (lis_slice_is(model_type, "llama") ||
        lis_slice_is(model_type, "llama3")) {
        return lis_loader_parse_llama3_config_json(json, json_len,
                                                   out_metadata);
    }
    if (lis_slice_is(model_type, "qwen3")) {
        return lis_loader_parse_qwen3_config_json(json, json_len,
                                                  out_metadata);
    }
    return LIS_STATUS_UNSUPPORTED_FORMAT;
}
