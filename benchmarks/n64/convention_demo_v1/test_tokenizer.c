#include "tokenizer.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    unsigned ids[512]; unsigned n=demo_tokenize((const uint8_t *)argv[1],strlen(argv[1]),ids,512);
    if(!n) return 1;
    for(unsigned i=0;i<n;i++) printf("%u%c",ids[i],i+1<n?' ':'\n');
}
