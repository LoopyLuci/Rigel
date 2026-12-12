// rigel-cpu-stubs.cpp -- the paged MoE runtime's GPU entry points, for a build with no GPU backend (RIGEL_CPU).
// Paged MoE is refused at context creation in this build, so none of these runs; they exist so the code links.
#include "moe_doorbell.h"
#include "moe_predictor.h"

extern "C" {
bool moe_doorbell_init(int, int, int) { return false; }
DoorbellPrekick * moe_doorbell_prekick_host(int) { return nullptr; }
void moe_doorbell_free() {}
bool moe_doorbell_is_active() { return false; }
LayerDoorbell * moe_doorbell_get_host_ptr() { return nullptr; }
LayerDoorbell * moe_doorbell_get_dev_ptr() { return nullptr; }
void moe_doorbell_log_stats() {}
void moe_doorbell_signal_unblock(int, void *) {}
bool moe_doorbell_dma_enabled() { return false; }
bool moe_doorbell_dma_submit(int, int) { return false; }
bool moe_doorbell_dma_submit_from(int, int, const char *) { return false; }
bool moe_doorbell_dma_store(int, int, char *) { return false; }
const uint64_t * moe_doorbell_lru_host(int) { return nullptr; }
void moe_doorbell_resolve_launch(void *, const int32_t *, const int32_t *, int32_t *, int64_t, int64_t, size_t, size_t,
                                 size_t, size_t, size_t, const int32_t *, int64_t, int64_t, size_t, const int32_t *,
                                 int64_t, int32_t, int32_t, int32_t, int32_t, const float *, size_t, const float *,
                                 size_t, bool) {}
void * moe_doorbell_plan_host(int) { return nullptr; }
void * moe_doorbell_plan_dev(int) { return nullptr; }
int moe_doorbell_plan_cap() { return 0; }
bool moe_doorbell_stage_init(size_t, int) { return false; }
void * moe_doorbell_stage_host() { return nullptr; }
void * moe_doorbell_stage_dev() { return nullptr; }
size_t moe_doorbell_stage_stride() { return 0; }
int moe_doorbell_stage_cap() { return 0; }

// The CUDA backend's hooks for the paged runtime's callbacks (declared in ggml-cuda.h). C linkage: only the name matters here.
void ggml_cuda_moe_slot_resolve_register(void *) {}
void ggml_cuda_moe_ffn_down_register(void *) {}

bool moe_predictor_init(const char *, int, int, int, int) { return false; }
void moe_predictor_free() {}
bool moe_predictor_is_ready() { return false; }
float moe_predictor_predict(const uint16_t *, uint16_t *, const int32_t *) { return 0.0f; }
}
