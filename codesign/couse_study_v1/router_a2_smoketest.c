#include <stdio.h>
#include "x5v6_moe.h"
int main(void) {float x[512]={0};uint8_t r[10]={0};x[0]=1.0f;x5v6_moe_routes(x,10,10,r);for(int i=0;i<10;++i) {if(r[i]>=10)return 3;} printf("router PASS first=%u\n",r[0]);return 0;}
