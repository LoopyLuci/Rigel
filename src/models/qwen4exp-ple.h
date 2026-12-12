#pragma once

// A Qwen4 file may leave out its per-layer embedding table. The model then runs without that term.
// no_alloc loads (a model made from metadata alone) have no tensors to ask and keep the term.
inline bool qwen4exp_ple_table_missing(bool no_alloc, bool table_in_file) {
    return !no_alloc && !table_in_file;
}
