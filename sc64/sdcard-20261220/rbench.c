#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include <string.h>
static double us(uint64_t t){static mach_timebase_info_data_t b;if(!b.denom)mach_timebase_info(&b);return t*(double)b.numer/b.denom/1000.0;}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
static uint64_t s=88172645463325252ull;static uint64_t rnd(){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
static uint64_t BASE=0;
static void run(int fd,const char*name,uint64_t span,size_t len,int n){
 void*buf;posix_memalign(&buf,4096,len>4096?len:4096);double*t=malloc(n*sizeof(double));int err=0;
 for(int i=0;i<n+50;i++){uint64_t off=BASE+(rnd()%(span/len))*len;uint64_t a=mach_absolute_time();ssize_t r=pread(fd,buf,len,off);uint64_t b=mach_absolute_time();if(r!=(ssize_t)len)err++;if(i>=50)t[i-50]=us(b-a);}
 double sum=0;for(int i=0;i<n;i++)sum+=t[i];qsort(t,n,sizeof(double),cmp);
 printf("%-28s len=%6zu n=%d mean=%.1f p50=%.1f p90=%.1f p99=%.1f max=%.1f err=%d\n",name,len,n,sum/n,t[n/2],t[n*9/10],t[n*99/100],t[n-1],err);}
int main(int c,char**v){int fd=open(v[1],O_RDONLY);if(fd<0){perror("open");return 1;}
 uint64_t cap=128177930240ull; if(c>2){BASE=strtoull(v[2],0,10);run(fd,"rand512 rawpart 5GiB",5ull<<30,512,3000);run(fd,"rand4096 rawpart 5GiB",5ull<<30,4096,2000);return 0;}
 run(fd,"rand512 first1GiB",1ull<<30,512,3000);
 run(fd,"rand512 first5GiB",5ull<<30,512,3000);
 run(fd,"rand512 whole card",cap,512,3000);
 run(fd,"rand4096 first5GiB",5ull<<30,4096,2000);
 run(fd,"rand64KiB first5GiB",5ull<<30,65536,500);
 // sequential
 void*buf;posix_memalign(&buf,4096,1<<20);uint64_t a=mach_absolute_time();for(int i=0;i<256;i++)pread(fd,buf,1<<20,(uint64_t)i<<20);uint64_t b=mach_absolute_time();printf("seq 256MiB 1MiB reads: %.1f MB/s\n",256.0/(us(b-a)/1e6));
 return 0;}
