// Codebook of the VQ3-64 tensor type (ggml type 45).
//
// The 128 entries and the scale constant below are copied from the
// llama-modchip project (https://github.com/synchopate/llama-modchip,
// patches/llama-modchip-v4.1.0.patch, file ggml/src/vq3_codebook.h), which is
// licensed under the Apache License 2.0. They define the file format, so a
// reader cannot work without them. The code that uses them is written here.
// See NOTICE.md.
#ifndef GGML_VQ3_CODEBOOK_H
#define GGML_VQ3_CODEBOOK_H

#include <stdint.h>

#define GGML_VQ3_G (8.6373016238e-03f)

static const int8_t ggml_vq3_cb[128][3] = {
    {  -24,  -19,  -24 },
    {  -37,  -20, -123 },
    {  -41,  -18,   18 },
    {   23,   -6,   27 },
    {   29,  -15,  -65 },
    {   -3,    4,    0 },
    {  -59,  -25,   72 },
    {  -68,  -13,  -66 },
    {   11,  -54, -122 },
    {  -84,   -5,   30 },
    {   35,  -51,   51 },
    {  -19,    8,   50 },
    {   54,    9,   62 },
    {   12,  -74,  -55 },
    {  -41,  -73,  -34 },
    {   16,   46,   19 },
    {  -62,  -70, -111 },
    {   69,  -14,  116 },
    {  -65,  -73,   20 },
    {   70,   11,   12 },
    {   75,   -2,  -40 },
    {   55,   43,  -65 },
    {   -6,   62, -121 },
    {  -47,   32,   16 },
    {   73,  -64,   65 },
    {  -22,   67,  121 },
    {   62,   61,   -9 },
    {    5,   80,  -18 },
    { -123,  -46,   55 },
    { -119,  -58,  -56 },
    {  -24, -120, -122 },
    {  -57,   48,  -72 },
    { -125,  -52,   -3 },
    {  -30,   77,   27 },
    {  -19, -126,  -11 },
    {   43, -118, -118 },
    {  -56,   69,  -22 },
    {   52, -122,  119 },
    {  120,    6, -116 },
    {  123,  -22,  -59 },
    {  124,  -26,  115 },
    {  127,    4,  -10 },
    {  -97, -121,  -34 },
    {  119,   46,  -48 },
    {  117,   54, -115 },
    {    7,  117,   76 },
    {    9,  120,   26 },
    { -122, -113,  102 },
    { -123, -114,   19 },
    {    5,  124,  -58 },
    {   51,  122,   -8 },
    {  100, -123,   51 },
    {  114, -111,  -62 },
    {   62,  123,   52 },
    {  -56,  119,  -59 },
    { -122,    6,  -31 },
    { -123,    8,  120 },
    { -121,   40, -121 },
    {  122, -120,   -3 },
    { -127,    1,   15 },
    {  114,  114,  111 },
    {  121,  114,   28 },
    { -114,   97,  118 },
    { -119,  116,   48 },
    {    5,  -19,   75 },
    {   16,  -14,  126 },
    {   10,    8, -122 },
    {  -18,  -41,  -70 },
    {   18,  -35,  -16 },
    {  -13,  -51,   18 },
    {  -37,  -47,  123 },
    {   29,   16,  -25 },
    {  -15,    8,  -63 },
    {  -15,   14,  120 },
    {  -19,  -71,   69 },
    {  -75,  -42,  -18 },
    {   31,  -64,  121 },
    {   60,   -2, -118 },
    {  -15,   37,  -26 },
    {    1,   49,   66 },
    {   20,  -81,    0 },
    {   43,   42,  120 },
    {   66,  -41,    8 },
    {   63,  -53,  -98 },
    {    4,   58,  -67 },
    {   63,  -62,  -38 },
    { -115,  -30, -124 },
    { -108,  -47,  118 },
    {   53,   59, -124 },
    {  -54,   31, -125 },
    {   58,   65,   56 },
    {  -62,   19,  123 },
    {   -5, -119,  115 },
    {  -66,   13,  -23 },
    {  -24, -121,   38 },
    {  -31, -120,  -66 },
    {  -61, -113,  118 },
    {  -63,   46,   65 },
    {   30, -121,   48 },
    {   35, -124,  -54 },
    {  118,  -18,   34 },
    {  -76, -122,   46 },
    {   56, -122,   -4 },
    {  118,   26,   62 },
    {  122,  -48, -117 },
    {  115,   44,  120 },
    {  122,  -56,  -12 },
    {   38,  112,  124 },
    { -113, -115, -109 },
    {  124,  -70,   44 },
    {  121,   55,   14 },
    {   63,  110,  -59 },
    {   25,  123, -120 },
    {  -47,  113, -121 },
    {  -24,  124,   -9 },
    {  116, -106,  119 },
    {  -51,  117,   60 },
    {  -40,  124,  122 },
    {  114, -118, -124 },
    { -115,   55,   13 },
    { -124,    4,  -76 },
    { -124,   26,   64 },
    {  -74,  117,    8 },
    { -119,   59,  -46 },
    {  110,  120, -115 },
    {  121,  116,  -38 },
    { -115,  114, -106 },
    { -122,  121,  -25 },
};

// Written for this project. Unpacks one block into 64 signed codebook values
// (before scaling) and eight sub-block multipliers. Weight j is
// d * GGML_VQ3_G * mult[j / 8] * qw[j].
//   - Bytes 0..19 give three values each, at positions j, j+22 and j+44.
//   - Bytes 20 and 21 give two values each (positions j and j+22).
//   - Bit 7 of byte j (j < 22) is bit j of a 24-bit word; bits 22 and 23 of the
//     word are bit 6 of bytes 20 and 21. Sub-block b has multiplier
//     ((word >> 3b) & 7) + 2.
static inline void ggml_vq3_unpack(const uint8_t qs[22], int8_t qw[64], int mult[8]) {
    uint32_t w = 0;
    for (int j = 0; j < 22; ++j) {
        if (qs[j] & 0x80U) {
            w |= 1U << j;
        }
    }
    w |= ((uint32_t)(qs[20] >> 6) & 1U) << 22;
    w |= ((uint32_t)(qs[21] >> 6) & 1U) << 23;
    for (int b = 0; b < 8; ++b) {
        mult[b] = (int)((w >> (3 * b)) & 0x7U) + 2;
    }
    for (int j = 0; j < 20; ++j) {
        const int c = qs[j] & 0x7F;
        qw[j]      = ggml_vq3_cb[c][0];
        qw[j + 22] = ggml_vq3_cb[c][1];
        qw[j + 44] = ggml_vq3_cb[c][2];
    }
    for (int j = 20; j < 22; ++j) {
        const int c = qs[j] & 0x7F;
        qw[j]      = ggml_vq3_cb[c][0];
        qw[j + 22] = ggml_vq3_cb[c][1];
    }
}

#endif // GGML_VQ3_CODEBOOK_H
