// The Qwen4 loader changes: the "qwen4" pre-tokenizer name, and a file with no per-layer embedding table.
#include "llama.h"
#include "gguf.h"
#include "../src/models/qwen4exp-ple.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

// the byte-level BPE alphabet: printable bytes map to themselves, the rest to U+0100 and up
static std::string byte_token(int b) {
    int cp = 0;
    int n = 0;
    for (int i = 0; i <= b; i++) {
        bool plain = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
        cp = plain ? i : 256 + n++;
    }
    std::string out;
    if (cp < 0x80) {
        out += (char) cp;
    } else {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    }
    return out;
}

// a vocab-only file with a byte-level BPE vocabulary and the given pre-tokenizer name
static void write_vocab(const char * path, const char * pre) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.context_length", 128);
    gguf_set_val_u32(g, "llama.embedding_length", 16);
    gguf_set_val_u32(g, "llama.block_count", 1);
    gguf_set_val_u32(g, "llama.feed_forward_length", 32);
    gguf_set_val_u32(g, "llama.attention.head_count", 2);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "llama.rope.dimension_count", 8);
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", pre);

    std::vector<std::string> toks;
    for (int b = 0; b < 256; b++) {
        toks.push_back(byte_token(b));
    }
    toks.push_back("ab");
    std::vector<const char *> ptrs;
    for (auto & t : toks) {
        ptrs.push_back(t.c_str());
    }
    std::vector<int32_t> types(toks.size(), 1);
    const char * merges[] = { "a b" };
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    CHECK(gguf_write_to_file(g, path, false));
    gguf_free(g);
}

static llama_model * load(const char * pre, const char * path) {
    write_vocab(path, pre);
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    return llama_model_load_from_file(path, mp);
}

static std::vector<llama_token> tokenize(llama_model * m, const char * text) {
    const llama_vocab * v = llama_model_get_vocab(m);
    std::vector<llama_token> out(256);
    int n = llama_tokenize(v, text, (int32_t) strlen(text), out.data(), (int32_t) out.size(), false, false);
    out.resize(n > 0 ? n : 0);
    return out;
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "test-qwen4-vocab.gguf";
    llama_backend_init();

    // the per-layer table rule
    CHECK(qwen4exp_ple_table_missing(false, false));   // a trimmed file: run without the term
    CHECK(!qwen4exp_ple_table_missing(false, true));   // the table is there: use it
    CHECK(!qwen4exp_ple_table_missing(true, false));   // metadata-only model: keep the term

    // the qwen4 name loads and tokenizes like qwen35
    llama_model * q4 = load("qwen4", path);
    CHECK(q4 != nullptr);
    llama_model * q35 = load("qwen35", path);
    CHECK(q35 != nullptr);
    if (q4 && q35) {
        const char * text = "Hello, world 123 ab";
        auto a = tokenize(q4, text);
        auto b = tokenize(q35, text);
        CHECK(!a.empty());
        CHECK(a == b);
    }
    if (q4) llama_model_free(q4);
    if (q35) llama_model_free(q35);

    // a name nobody knows is still refused
    llama_model * bad = load("no-such-pretokenizer", path);
    CHECK(bad == nullptr);
    if (bad) llama_model_free(bad);

    remove(path);
    llama_backend_free();
    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    fprintf(stderr, "ok\n");
    return EXIT_SUCCESS;
}
