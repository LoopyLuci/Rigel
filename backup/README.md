# Backup of llama.cpp local edits, 2026-12-16

`llama-cpp-local-edits.patch` holds uncommitted server changes that sat in ModelMistress's llama.cpp submodule,
on top of upstream llama.cpp (https://github.com/ggml-org/llama.cpp, MIT) commit 7fee1784646b.

Restore:

    git clone https://github.com/ggml-org/llama.cpp.git
    cd llama.cpp
    git checkout -b local-edits 7fee1784646b6196bdff9c144326217720099a3c
    git am --keep-cr /path/to/llama-cpp-local-edits.patch
