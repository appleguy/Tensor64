/* Compile against the staged --g3-trained-router-only decoder. */
#include "e2e_core.h"
#include <stdio.h>

int main(void) {
    e_model model = {0};
    /* NULL state/backend would be dereferenced if the guard fell through. */
    if (e_step(&model, NULL, NULL, 0, false) != -1) return 1;
    puts("missing trained router fails closed: PASS");
    return 0;
}
