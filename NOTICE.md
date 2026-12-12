# Rigel

Rigel is ModelMistress's own inference engine for Windows and AMD GPUs (HIP), with paged mixture-of-experts. It is a
standalone snapshot, not a fork: it has its own history and no link to its source.

It was made from Betelgeuse (https://github.com/Betelgeuse-AI/Betelgeuse, commit a6b46ade3), which is itself derived from
llama.cpp and ggml (MIT, Copyright (c) 2023-2026 The ggml authors; see LICENSE). The Windows and HIP port, the program
names `rigel-server` and `rigel-cli`, and everything added after this commit are ModelMistress's.

Built by ModelMistress's `src/build.rs` (`cargo build --features rigel-engine`; see docs/rigel.md in that repository).

## Synchopate quantization types (44 and 45)

Rigel reads two weight formats used by the Synchopate "MaxQ" models: type 44 (FRACTAL_64, 30 bytes per 64 weights) and
type 45 (VQ3_64, 24 bytes per 64 weights). The block layouts and the 128-entry codebook in `ggml/src/vq3_codebook.h`
come from the llama-modchip patch by Synchopate (https://github.com/synchopate/llama-modchip), licensed under the Apache
License 2.0. The table is copied as data; the decoders, dot products, tests and everything that uses it were written for
Rigel. Apache-2.0 requires this notice to travel with the table. Both types are read only: Rigel has no quantizer for
them, and they run on the CPU (GPU backends do not list them, so the scheduler keeps those tensors on the CPU).
