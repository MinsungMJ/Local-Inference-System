#include "lis/backend.h"

#include <stddef.h>
#include <string.h>

/* Borrowed tensor storage (including a safetensors payload following its
 * variable-length header) is byte-addressed, with no F32 alignment promise. */
static float lis_read_f32(const unsigned char *data, size_t index)
{
    float value;

    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static void lis_write_f32(unsigned char *data, size_t index, float value)
{
    memcpy(data + index * sizeof(value), &value, sizeof(value));
}

static lis_status lis_cpu_reference_add(const lis_operator_binary *request)
{
    const unsigned char *lhs = request->lhs.data;
    const unsigned char *rhs = request->rhs.data;
    unsigned char *out = request->out->storage.data;
    size_t count = 0;
    size_t index;
    lis_status status;

    status = lis_tensor_shape_element_count(&request->lhs.shape, &count);
    if (status != LIS_STATUS_OK) {
        return status;
    }

    for (index = 0; index < count; ++index) {
        lis_write_f32(out, index, lis_read_f32(lhs, index) +
                                  lis_read_f32(rhs, index));
    }

    return LIS_STATUS_OK;
}

static lis_status lis_cpu_reference_matmul(const lis_operator_matmul *request)
{
    const unsigned char *lhs = request->lhs.data;
    const unsigned char *rhs = request->rhs.data;
    unsigned char *out = request->out->storage.data;
    const size_t rows = request->lhs.shape.dims[0];
    const size_t inner = request->lhs.shape.dims[1];
    const size_t cols = request->rhs.shape.dims[1];
    size_t row;

    for (row = 0; row < rows; ++row) {
        size_t col;

        for (col = 0; col < cols; ++col) {
            float sum = 0.0f;
            size_t inner_index;

            for (inner_index = 0; inner_index < inner; ++inner_index) {
                sum += lis_read_f32(lhs, row * inner + inner_index) *
                       lis_read_f32(rhs, inner_index * cols + col);
            }
            lis_write_f32(out, row * cols + col, sum);
        }
    }

    return LIS_STATUS_OK;
}

static lis_status lis_cpu_reference_execute(const lis_backend *backend,
                                            const lis_operator_request *request)
{
    (void)backend;

    switch (request->kind) {
    case LIS_OPERATOR_ADD:
        return lis_cpu_reference_add(&request->args.binary);
    case LIS_OPERATOR_MATMUL:
        return lis_cpu_reference_matmul(&request->args.matmul);
    }

    return LIS_STATUS_UNSUPPORTED;
}

const lis_backend *lis_backend_cpu_reference(void)
{
    static const lis_backend backend = {
        .kind = LIS_BACKEND_KIND_CPU_REFERENCE,
        .name = "cpu_reference",
        .memory_domain = LIS_BACKEND_MEMORY_HOST,
        .execute = lis_cpu_reference_execute,
    };

    return &backend;
}
