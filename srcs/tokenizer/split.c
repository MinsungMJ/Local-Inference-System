#include "lis/tokenizer.h"

#include "unicode_tables.h"

#include <stdint.h>
#include <string.h>

/*
 * Splits text into the pieces that BPE then encodes one at a time.
 *
 * This implements two fixed regular expressions, not a regex engine:
 *
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)        contraction
 *   [^\r\n\p{L}\p{N}]?\p{L}+            letters, with one leading character
 *   \p{N}{1,3}  (Llama-3)  \p{N}  (Qwen3)
 *    ?[^\s\p{L}\p{N}]+[\r\n]*           symbols, then newlines
 *   \s*[\r\n]+                          whitespace up to the last newline
 *   \s+(?!\S)                           whitespace, leaving one before text
 *   \s+
 *
 * The first alternative that matches wins. Every code point is a letter, a
 * number, whitespace, or something else, so one of them always matches.
 */

typedef enum {
    CLASS_LETTER,
    CLASS_NUMBER,
    CLASS_SPACE,
    CLASS_OTHER
} code_class;

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

/* Decode one code point. Returns its length, or 0 for invalid UTF-8. */
static size_t lis_utf8_decode(const char *text, size_t len, uint32_t *out)
{
    static const uint32_t minimum[5] = { 0, 0, 0x80U, 0x800U, 0x10000U };
    const unsigned char *bytes = (const unsigned char *)text;
    uint32_t value;
    size_t count;
    size_t index;

    if (len == 0) {
        return 0;
    }
    if (bytes[0] < 0x80U) {
        *out = bytes[0];
        return 1;
    }
    if ((bytes[0] & 0xE0U) == 0xC0U) {
        count = 2;
        value = bytes[0] & 0x1FU;
    } else if ((bytes[0] & 0xF0U) == 0xE0U) {
        count = 3;
        value = bytes[0] & 0x0FU;
    } else if ((bytes[0] & 0xF8U) == 0xF0U) {
        count = 4;
        value = bytes[0] & 0x07U;
    } else {
        return 0;
    }
    if (count > len) {
        return 0;
    }
    for (index = 1; index < count; ++index) {
        if ((bytes[index] & 0xC0U) != 0x80U) {
            return 0;
        }
        value = (value << 6) | (bytes[index] & 0x3FU);
    }
    if (value < minimum[count] || value > 0x10FFFFU ||
        (value >= 0xD800U && value <= 0xDFFFU)) {
        return 0;
    }
    *out = value;
    return count;
}

static int lis_in_ranges(const lis_code_range *ranges, size_t count,
                         uint32_t value)
{
    size_t low = 0;
    size_t high = count;

    while (low < high) {
        const size_t middle = low + (high - low) / 2U;

        if (value < ranges[middle].first) {
            high = middle;
        } else if (value > ranges[middle].last) {
            low = middle + 1U;
        } else {
            return 1;
        }
    }
    return 0;
}

static code_class lis_classify(uint32_t value)
{
    if (lis_in_ranges(LIS_UNICODE_LETTERS, ARRAY_LEN(LIS_UNICODE_LETTERS),
                      value)) {
        return CLASS_LETTER;
    }
    if (lis_in_ranges(LIS_UNICODE_NUMBERS, ARRAY_LEN(LIS_UNICODE_NUMBERS),
                      value)) {
        return CLASS_NUMBER;
    }
    if (lis_in_ranges(LIS_UNICODE_SPACES, ARRAY_LEN(LIS_UNICODE_SPACES),
                      value)) {
        return CLASS_SPACE;
    }
    return CLASS_OTHER;
}

/* The code point at `offset`; its length is 0 at the end of the text. */
typedef struct {
    uint32_t value;
    size_t length;
    code_class kind;
} code_point;

static code_point lis_code_point_at(const char *text, size_t len,
                                    size_t offset)
{
    code_point point = { 0, 0, CLASS_OTHER };

    point.length = lis_utf8_decode(text + offset, len - offset, &point.value);
    if (point.length != 0) {
        point.kind = lis_classify(point.value);
    }
    return point;
}

/* Extend a run of one class, up to `limit` code points. */
static size_t lis_run_end(const char *text, size_t len, size_t offset,
                          code_class kind, size_t limit)
{
    while (limit-- > 0) {
        const code_point point = lis_code_point_at(text, len, offset);

        if (point.length == 0 || point.kind != kind) {
            break;
        }
        offset += point.length;
    }
    return offset;
}

static size_t lis_match_contraction(const char *text, size_t len)
{
    static const char *const endings[] = { "s", "t", "re", "ve",
                                           "m", "ll", "d" };
    size_t index;

    if (text[0] != '\'') {
        return 0;
    }
    /* U+017F, the long s, equals "s" when case is ignored. */
    if (len >= 3 && memcmp(text + 1, "\xC5\xBF", 2) == 0) {
        return 3;
    }
    for (index = 0; index < ARRAY_LEN(endings); ++index) {
        const size_t count = strlen(endings[index]);
        size_t matched = 0;

        while (matched < count && matched + 1U < len &&
               (text[matched + 1U] | 0x20) == endings[index][matched]) {
            ++matched;
        }
        if (matched == count) {
            return count + 1U;
        }
    }
    return 0;
}

static size_t lis_match_whitespace(const char *text, size_t len)
{
    size_t end = 0;
    size_t last = 0;
    size_t newline_end = 0;

    for (;;) {
        const code_point point = lis_code_point_at(text, len, end);

        if (point.length == 0 || point.kind != CLASS_SPACE) {
            break;
        }
        last = end;
        end += point.length;
        if (point.value == '\r' || point.value == '\n') {
            newline_end = end;
        }
    }
    if (newline_end != 0) {
        return newline_end;
    }
    /* Text follows: leave it the last whitespace character, if not alone. */
    return end < len && last != 0 ? last : end;
}

size_t lis_split_next(lis_split_rule rule, const char *text, size_t len)
{
    code_point first;
    size_t end;

    if (rule == LIS_SPLIT_NONE || text == NULL || len == 0) {
        return len;
    }
    end = lis_match_contraction(text, len);
    if (end != 0) {
        return end;
    }
    first = lis_code_point_at(text, len, 0);
    if (first.length == 0) {
        return len;
    }
    if (first.kind == CLASS_NUMBER) {
        return lis_run_end(text, len, 0, CLASS_NUMBER,
                           rule == LIS_SPLIT_LLAMA3 ? 3U : 1U);
    }
    if (first.kind == CLASS_LETTER) {
        return lis_run_end(text, len, 0, CLASS_LETTER, SIZE_MAX);
    }
    if (first.value != '\r' && first.value != '\n') {
        end = lis_run_end(text, len, first.length, CLASS_LETTER, SIZE_MAX);
        if (end > first.length) {
            return end;
        }
    }
    if (first.kind == CLASS_OTHER || first.value == ' ') {
        const size_t start = first.value == ' ' ? first.length : 0U;

        end = lis_run_end(text, len, start, CLASS_OTHER, SIZE_MAX);
        if (end > start) {
            while (end < len && (text[end] == '\r' || text[end] == '\n')) {
                ++end;
            }
            return end;
        }
    }
    return lis_match_whitespace(text, len);
}

/* --- NFC check --- */

static uint32_t lis_combining_class(uint32_t value)
{
    size_t low = 0;
    size_t high = ARRAY_LEN(LIS_UNICODE_COMBINING);

    while (low < high) {
        const size_t middle = low + (high - low) / 2U;

        if (value < LIS_UNICODE_COMBINING[middle].first) {
            high = middle;
        } else if (value > LIS_UNICODE_COMBINING[middle].last) {
            low = middle + 1U;
        } else {
            return LIS_UNICODE_COMBINING[middle].combining_class;
        }
    }
    return 0;
}

static int lis_pair_composes(uint32_t first, uint32_t second)
{
    size_t low = 0;
    size_t high = ARRAY_LEN(LIS_UNICODE_COMPOSITIONS);

    /* Hangul syllables compose by rule and are not in the table. */
    if (first >= 0x1100U && first <= 0x1112U) {
        return second >= 0x1161U && second <= 0x1175U;
    }
    if (first >= 0xAC00U && first <= 0xD7A3U) {
        return (first - 0xAC00U) % 28U == 0 && second >= 0x11A8U &&
               second <= 0x11C2U;
    }
    while (low < high) {
        const size_t middle = low + (high - low) / 2U;
        const lis_composition *entry = &LIS_UNICODE_COMPOSITIONS[middle];

        if (entry->second < second ||
            (entry->second == second && entry->first < first)) {
            low = middle + 1U;
        } else if (entry->second == second && entry->first == first) {
            return 1;
        } else {
            high = middle;
        }
    }
    return 0;
}

/*
 * Would normalising compose `mark` with the starter before it?
 *
 * Normalising takes the starter apart first. A mark whose class is lower than
 * that of a part of the starter moves in front of that part, so it can also
 * compose with what is left once the part is gone. U+00E2 U+0323 is an example:
 * the dot below first composes with the plain "a".
 */
static int lis_mark_composes(uint32_t starter, uint32_t mark, uint32_t class)
{
    for (;;) {
        const lis_composition *parts = NULL;
        size_t index;

        if (lis_pair_composes(starter, mark)) {
            return 1;
        }
        if (class == 0) {
            return 0;
        }
        for (index = 0; index < ARRAY_LEN(LIS_UNICODE_COMPOSITIONS); ++index) {
            if (LIS_UNICODE_COMPOSITIONS[index].composite == starter) {
                parts = &LIS_UNICODE_COMPOSITIONS[index];
                break;
            }
        }
        if (parts == NULL || class >= lis_combining_class(parts->second)) {
            return 0;
        }
        starter = parts->first;
    }
}

static int lis_text_is_nfc(const char *text, size_t len)
{
    uint32_t starter = 0;
    uint32_t previous_class = 0;
    size_t offset = 0;

    while (offset < len) {
        uint32_t value = 0;
        uint32_t class = 0;

        offset += lis_utf8_decode(text + offset, len - offset, &value);
        /* Nothing below U+0300 changes, reorders, or joins what precedes. */
        if (value >= 0x300U) {
            if (lis_in_ranges(LIS_UNICODE_NEVER_NFC,
                              ARRAY_LEN(LIS_UNICODE_NEVER_NFC), value)) {
                return 0;
            }
            class = lis_combining_class(value);
            if (class != 0 && previous_class > class) {
                return 0;
            }
            /* A mark of the same class in between keeps the two apart. */
            if ((previous_class == 0 || previous_class < class) &&
                lis_mark_composes(starter, value, class)) {
                return 0;
            }
        }
        if (class == 0) {
            starter = value;
        }
        previous_class = class;
    }
    return 1;
}

lis_status lis_split_check_text(const char *text, size_t len, int require_nfc)
{
    size_t offset = 0;

    if (text == NULL && len > 0) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }
    while (offset < len) {
        uint32_t value;
        const size_t length = lis_utf8_decode(text + offset, len - offset,
                                              &value);

        if (length == 0) {
            return LIS_STATUS_FORMAT;
        }
        offset += length;
    }
    return !require_nfc || lis_text_is_nfc(text, len)
               ? LIS_STATUS_OK
               : LIS_STATUS_UNSUPPORTED;
}
