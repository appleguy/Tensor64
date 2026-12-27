/* Host-only materialization, no middleware. */
#include <stdio.h>
#include "projection_choice.h"

static struct projection_state st;
int main(void) {
    int n=projection_choose(&st,projection_tops,projection_previous);
    if (n!=57 || projection_post(&st,31920)!=8) return 1;
    printf("{\"state\":%zu,\"misses\":%d,\"jobs\":[",sizeof(st),n);
    for (unsigned j=0;j<63;j++) printf("%s%u",j?",":"",(unsigned)st.jobs[j]);
    printf("],\"post\":[");
    for (unsigned j=0;j<8;j++) printf("%s%u",j?",":"",(unsigned)st.post[j]);
    puts("]}");
    return 0;
}
/* Author · tensor64-sim · Codex GPT-6.3 Astra Extra High · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.11.14.2 */
