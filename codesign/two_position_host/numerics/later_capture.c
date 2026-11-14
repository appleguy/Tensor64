/* Native-endian private diagnostics from the replay's actual decoder state. */
#include <stdio.h>
#include <stdlib.h>
void b_later_dump(const char *name,unsigned head,const void *p,unsigned n) {
    const char *dir=getenv("B_LATER_DIR"); char path[4096];
    if(!dir || snprintf(path,sizeof path,"%s/c.%s.%u",dir,name,head)>=(int)sizeof path) exit(90);
    FILE *f=fopen(path,"wb"); if(!f || fwrite(p,1,n,f)!=n || fclose(f)) exit(90);
}
