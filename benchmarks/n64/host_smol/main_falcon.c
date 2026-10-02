#include <stdbool.h>
#include <stdio.h>
#include "../falcon_decoder.h"

int main(void)
{
    bool ok = benchmark_falcon_decoder();
    fprintf(stderr, "native falcon decoder: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
