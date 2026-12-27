#include "vocab.h"
#include "prompts.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Host fixture only. The published GGUF vocabulary fits in this prefix. */
static unsigned char input[512 * 1024];
static unsigned reads;
static int io_error;

int tb_read(uint32_t offset, void *dst, size_t size)
{
    ++reads;
    if (io_error || offset > sizeof(input) || size > sizeof(input) - offset)
        return -1;
    memcpy(dst, input + offset, size);
    return 0;
}

static void expect_piece(int token, const char *expected, int length)
{
    char out[32];
    assert(tb_piece(token, out, length + 1) == length);
    assert(memcmp(out, expected, (size_t)length) == 0);
    assert(out[length] == '\0');
}

static void expect_prompt(const int *tokens, int count, const char *expected)
{
    char rendered[128];
    int length = 0;
    for (int i = 0; i < count; ++i) {
        int size = tb_piece(tokens[i], rendered + length, (int)sizeof(rendered) - length);
        assert(size >= 0);
        length += size;
    }
    assert(strcmp(rendered, expected) == 0);
}

int main(int argc, char **argv)
{
    char out[32];
    assert(tb_piece(0, out, sizeof(out)) < 0);
    if (argc == 2 && strcmp(argv[1], "--gguf-prefix-stdin") == 0) {
        assert(fread(input, 1, sizeof(input), stdin) == sizeof(input));
        assert(memcmp(input, "GGUF", 4) == 0);
        assert(tb_vocab_init(909) == 0);
        assert(reads == 123);
        expect_piece(13, "<think>", 7);
        expect_piece(14, "</think>", 8);
        expect_piece(15, "\0", 1);
        expect_piece(24, "    ", 4);
        expect_piece(25, "\n", 1);
        expect_prompt(tb_prompt, TB_PROMPT_COUNT,
                      " <|user|>\nWhy is the sky blue?\n<|end|>\n<|assistant|>\n");
        expect_prompt(tb_mirror, TB_MIRROR_COUNT,
                      " <|user|>\nWhy does a bathroom mirror fog up after a hot shower?"
                      " Explain it to a curious child.\n<|end|>\n<|assistant|>\n");
        return 0;
    }
    assert(argc == 1);
    /* The first 64-bit length straddles a buffered read boundary. */
    uint32_t first = 4093;
    uint32_t offset = first;
    const char *pieces[] = {("\xe2\x96\x81" "blue"), "<0x00>", "<0xFF>", "<think>"};
    for (size_t i = 0; i < sizeof(pieces) / sizeof(pieces[0]); ++i) {
        size_t length = strlen(pieces[i]);
        input[offset] = (unsigned char)length;
        memcpy(input + offset + 8, pieces[i], length);
        offset += 8 + (uint32_t)length;
    }
    assert(tb_vocab_init(first) == 0);
    assert(reads < 70);
    expect_piece(0, " blue", 5);
    expect_piece(1, "\0", 1);
    expect_piece(2, "\xff", 1);
    expect_piece(3, "<think>", 7);
    expect_piece(TB_VOCAB - 1, "", 0);
    assert(tb_piece(0, out, 5) < 0);
    assert(tb_piece(-1, out, sizeof(out)) < 0);
    assert(tb_piece(TB_VOCAB, out, sizeof(out)) < 0);
    io_error = 1;
    assert(tb_piece(0, out, sizeof(out)) < 0);
    assert(tb_vocab_init(first) < 0);
    io_error = 0;
    assert(tb_piece(0, out, sizeof(out)) < 0);
    input[first + 7] = 1;
    assert(tb_vocab_init(first) < 0);
    assert(tb_vocab_init(UINT32_MAX) < 0);
    return 0;
}
