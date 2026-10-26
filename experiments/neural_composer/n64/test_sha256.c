#include "sha256.h"

#include <stdio.h>
#include <string.h>

static int check(const void *data, size_t bytes, const char *expected)
{
    nc_sha256_ctx ctx;
    uint8_t digest[32];
    char text[65];
    nc_sha256_init(&ctx);
    nc_sha256_update(&ctx, data, bytes);
    nc_sha256_final(&ctx, digest);
    nc_sha256_hex(digest, text);
    if (strcmp(text, expected) == 0) return 1;
    fprintf(stderr, "SHA-256 mismatch: %s != %s\n", text, expected);
    return 0;
}

int main(void)
{
    nc_sha256_ctx ctx;
    uint8_t digest[32];
    char text[65];
    const char *abc = "abc";
    nc_sha256_init(&ctx);
    nc_sha256_update(&ctx, abc, 1);
    nc_sha256_update(&ctx, abc + 1, 2);
    nc_sha256_final(&ctx, digest);
    nc_sha256_hex(digest, text);
    if (strcmp(text, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) {
        fprintf(stderr, "SHA-256 streaming mismatch: %s\n", text);
        return 1;
    }
    if (!check("", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        || !check(abc, 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"))
        return 1;
    puts("SHA-256 vectors PASS");
    return 0;
}
