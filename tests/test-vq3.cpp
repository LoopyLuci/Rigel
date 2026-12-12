// VQ3-64 (ggml type 45) is read only: check the block layout, the dequantizer
// and that the CPU dot product agrees with it.

#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

// first rows of the shared codebook, enough to hand-check one block
static const int8_t CB0[3] = { -24, -19, -24 };
static const int8_t CB5[3] = { -3, 4, 0 };

int main() {
    ggml_cpu_init();
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_VQ3_64);
    assert(tr->blck_size == 64);
    assert(tr->type_size == 24);
    assert(tr->is_quantized);
    assert(ggml_row_size(GGML_TYPE_VQ3_64, 256) == 96);

    // one block: scale 1.0, every index 0 except byte 1 (index 5), all multipliers 2
    uint8_t blk[24] = {};
    const uint16_t one = 0x3C00; // fp16 1.0
    memcpy(blk, &one, 2);
    uint8_t * qs = blk + 2;
    qs[1] = 5;

    float y[64];
    tr->to_float(blk, y, 64);

    const float g = 8.6373016238e-03f;
    for (int j = 0; j < 20; j++) {
        const int8_t * c = (j == 1) ? CB5 : CB0;
        assert(fabsf(y[j]      - g * 2 * c[0]) < 1e-6f);
        assert(fabsf(y[j + 22] - g * 2 * c[1]) < 1e-6f);
        assert(fabsf(y[j + 44] - g * 2 * c[2]) < 1e-6f);
    }
    for (int j = 20; j < 22; j++) {
        assert(fabsf(y[j]      - g * 2 * CB0[0]) < 1e-6f);
        assert(fabsf(y[j + 22] - g * 2 * CB0[1]) < 1e-6f);
    }

    // sub-block scales: set bit 7 of byte 0 (low bit of sub-block 0's 3-bit field): multiplier 3
    qs[0] |= 0x80;
    tr->to_float(blk, y, 64);
    assert(fabsf(y[0] - g * 3 * CB0[0]) < 1e-6f);
    assert(fabsf(y[8] - g * 2 * CB0[0]) < 1e-6f);
    // bit 6 of byte 21 is bit 23 of the scale word: top bit of sub-block 7 -> multiplier 2 + 4
    qs[21] |= 0x40;
    tr->to_float(blk, y, 64);
    assert(fabsf(y[56] - g * 6 * CB0[2]) < 1e-6f);
    assert(fabsf(y[55] - g * 2 * CB0[2]) < 1e-6f);

    // dot product against Q8_0 activations matches the dequantized row
    std::vector<uint8_t> row(24 * 4);
    for (int b = 0; b < 4; b++) {
        memcpy(&row[b * 24], &one, 2);
        for (int j = 0; j < 22; j++) {
            row[b * 24 + 2 + j] = (uint8_t) ((b * 31 + j * 7) & 0x7F) | (uint8_t) (((b + j) & 1) << 7);
        }
    }
    float w[256], x[256];
    tr->to_float(row.data(), w, 256);
    for (int i = 0; i < 256; i++) {
        x[i] = sinf(0.37f * i) * 0.5f;
    }
    std::vector<uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_0, 256));
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(x, xq.data(), 256);
    float xd[256];
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(xq.data(), xd, 256);

    double want = 0;
    for (int i = 0; i < 256; i++) {
        want += (double) w[i] * xd[i];
    }
    float got = 0;
    ggml_get_type_traits_cpu(GGML_TYPE_VQ3_64)->vec_dot(256, &got, 0, row.data(), 0, xq.data(), 0, 1);
    assert(fabs(got - want) <= 1e-3 * (1.0 + fabs(want)));


    // Fractal-64 (type 44): hand-packed block
    {
        const ggml_type_traits * ft = ggml_get_type_traits(GGML_TYPE_FRACTAL_64);
        assert(ft->blck_size == 64 && ft->type_size == 30 && ft->is_quantized);
        uint8_t fb[30] = {};
        memcpy(fb, &one, 2);
        uint8_t * sc = fb + 2;
        uint8_t * fq = fb + 6;
        uint8_t * fh = fb + 22;
        sc[0] = 0x30;   // sub-block 0: 4 + 0, sub-block 4: 4 + 3
        fq[0] = 0x01;   // weight 0: low bits 01
        float f[64];
        ft->to_float(fb, f, 64);
        assert(f[0]  == 4.0f * -8.0f);    // index 1 -> -8, times 4
        assert(f[1]  == 4.0f * -14.0f);   // index 0 -> -14
        assert(f[32] == 7.0f * -14.0f);   // sub-block 4 scale 7
        fh[0] |= 0x01;                    // weight 0: high bit -> index 5 -> +4
        fh[0] |= 0x08;                    // weight 24 (g=1, k=8): index 4 -> +1
        ft->to_float(fb, f, 64);
        assert(f[0]  == 4.0f * 4.0f);
        assert(f[24] == 4.0f * 1.0f);

        std::vector<uint8_t> frow(30 * 4);
        for (int b = 0; b < 4; b++) {
            memcpy(&frow[b * 30], &one, 2);
            for (int j = 0; j < 28; j++) {
                frow[b * 30 + 2 + j] = (uint8_t) (b * 37 + j * 11 + 5);
            }
        }
        float fw[256];
        ft->to_float(frow.data(), fw, 256);
        double fwant = 0;
        for (int i = 0; i < 256; i++) {
            fwant += (double) fw[i] * xd[i];
        }
        float fgot = 0;
        ggml_get_type_traits_cpu(GGML_TYPE_FRACTAL_64)->vec_dot(256, &fgot, 0, frow.data(), 0, xq.data(), 0, 1);
        assert(fabs(fgot - fwant) <= 1e-3 * (1.0 + fabs(fwant)));
    }

    // the CPU dot product of type 44 against its dequantizer, over many random rows (the SIMD unpacker)
    {
        const ggml_type_traits * ft = ggml_get_type_traits(GGML_TYPE_FRACTAL_64);
        const ggml_type_traits_cpu * fc = ggml_get_type_traits_cpu(GGML_TYPE_FRACTAL_64);
        uint32_t seed = 12345;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (int row = 0; row < 200; row++) {
            std::vector<uint8_t> w(30 * 8);
            for (auto & v : w) v = (uint8_t) rnd();
            for (int b = 0; b < 8; b++) { const uint16_t d = 0x2C00; memcpy(&w[b * 30], &d, 2); }
            std::vector<float> x(512);
            for (auto & v : x) v = (float) (rnd() % 2001) / 1000.0f - 1.0f;
            std::vector<uint8_t> q(34 * 16);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(x.data(), q.data(), 512);
            std::vector<float> wf(512), qf(512);
            ft->to_float(w.data(), wf.data(), 512);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), qf.data(), 512);
            double want = 0;
            for (int i = 0; i < 512; i++) want += (double) wf[i] * qf[i];
            float got = 0;
            fc->vec_dot(512, &got, 0, w.data(), 0, q.data(), 0, 1);
            assert(fabs(got - want) <= 1e-3 * (1.0 + fabs(want)));
        }
    }

    printf("test-vq3: ok\n");
    return 0;
}
