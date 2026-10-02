#include <stdbool.h>
#include <stdio.h>
#include "../smol_decoder.h"

int main(void)
{
    bool ok = benchmark_smol_decoder();
    fprintf(stderr, "native smol decoder: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
