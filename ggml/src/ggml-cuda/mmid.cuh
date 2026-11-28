#pragma once

#include "ggml.h"

#include <cstdint>

inline int ggml_cuda_moe_zero_expert(const ggml_tensor * ids) {
    for (const ggml_tensor * t = ids; t != nullptr; t = t->view_src) {
        if (t->op == GGML_OP_MOE_SLOT_RESOLVE_KICK) {
            if (ggml_get_op_params_i32(t, 2) != 0) {
                const int32_t sentinel = ggml_get_op_params_i32(t, 1);
                return sentinel >= 0 ? sentinel : -1;
            }
            return -1;
        }
    }
    return -1;
}

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, const int zero_expert, cudaStream_t stream);
