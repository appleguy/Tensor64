/* Called only by the private instrumented copy of e2e_core.c. */
#include <stdio.h>
#include <stdlib.h>
void b_wza2_trace(const char *name, unsigned step, const float *x, unsigned n) {
    const char *dir=getenv("B_WZA2_TRACE_DIR"); char path[4096];
    if (!dir || snprintf(path,sizeof path,"%s/c.%02u.%s.bin",dir,step,name)>=(int)sizeof path) exit(90);
    FILE *f=fopen(path,"wb"); if(!f) exit(90);
    if(fwrite(x,sizeof(float),n,f)!=n || fclose(f)) exit(90);
}
