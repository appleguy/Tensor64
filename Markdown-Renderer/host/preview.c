/* Host-only PNG exporter. NOT compiled into the portable rendering engine. */
#define _POSIX_C_SOURCE 200809L
#include "../renderer.h"
#include <png.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static char *read_md(const char *path,size_t *len) {
    FILE *f=fopen(path,"rb");
    if (!f) {fprintf(stderr,"open %s: %s\n",path,strerror(errno));return NULL;}
    if (fseek(f,0,SEEK_END) || ftell(f)<0) {fclose(f);return NULL;}
    long n=ftell(f);
    if (n<0 || n>1024*1024 || fseek(f,0,SEEK_SET)) {fclose(f);return NULL;}
    char *text=(char*)malloc((size_t)n+1);
    if (!text) {fclose(f);return NULL;}
    if (fread(text,1,(size_t)n,f)!=(size_t)n) {fclose(f);free(text);return NULL;}
    fclose(f);text[n]=0;*len=(size_t)n;
    return text;
}
static int save_png(const char *name,const t64_canvas *c) {
    FILE *f=fopen(name,"wb");
    if (!f) return -1;
    png_structp png=png_create_write_struct(PNG_LIBPNG_VER_STRING,NULL,NULL,NULL);
    if (!png) {fclose(f);return -1;}
    png_infop info=png_create_info_struct(png);
    if (!info) {png_destroy_write_struct(&png,NULL);fclose(f);return -1;}
    if (setjmp(png_jmpbuf(png))) {png_destroy_write_struct(&png,&info);fclose(f);return -1;}
    png_init_io(png,f);
    png_set_IHDR(png,info,(png_uint_32)c->width,(png_uint_32)c->height,
                 8,PNG_COLOR_TYPE_RGB,PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT,PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png,info);
    png_bytep *rows=(png_bytep*)malloc((size_t)c->height*sizeof(*rows));
    if (!rows) {png_destroy_write_struct(&png,&info);fclose(f);return -1;}
    for (int y=0;y<c->height;y++) rows[y]=c->rgb+(size_t)y*c->stride;
    png_write_image(png,rows);
    png_write_end(png,NULL);
    free(rows);png_destroy_write_struct(&png,&info);
    fclose(f);return 0;
}
static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec*1000.0+(double)t.tv_nsec/1000000.0;
}
int main(int argc,char **argv) {
    const char *input="samples/showcase.md",*output=NULL;
    int width=1920,height=1080,repeat=1;
    size_t page=1,pages=0;
    for (int i=1;i<argc;i+=2) {
        const char *key=argv[i],*arg=i+1<argc?argv[i+1]:"";
        if (!strcmp(key,"--input") && *arg) input=arg;
        else if (!strcmp(key,"--output") && *arg) output=arg;
        else if (!strcmp(key,"--width") && *arg) width=atoi(arg);
        else if (!strcmp(key,"--height") && *arg) height=atoi(arg);
        else if (!strcmp(key,"--repeat") && *arg) repeat=atoi(arg);
        else if (!strcmp(key,"--page") && *arg>='0' && *arg<='9') {
            char *end;
            errno=0;
            uintmax_t value=strtoumax(arg,&end,10);
            if (errno || *end || !value || value>SIZE_MAX) return 2;
            page=(size_t)value;
        }
        else {
            fprintf(stderr,"Usage: %s [--input file.md] [--output file.png] "
                    "[--width 1920] [--height 1080] [--repeat 1] [--page 1]\n",argv[0]);
            return 2;
        }
    }
    if (width<360 || height<240 || width>8192 || height>8192 ||
        repeat<1 || repeat>1000) return 2;
    char default_output[64];
    if (!output && page>1) {
        snprintf(default_output,sizeof(default_output),"preview-%dx%d-page-%zu.png",width,height,page);
        output=default_output;
    }
    if (!output) output="preview-1920x1080.png";
    size_t len=0;
    char *md=read_md(input,&len);
    if (!md) return 2;
    size_t total=(size_t)width*height*3;
    uint8_t *buffer=(uint8_t*)malloc(total);
    if (!buffer) {free(md);return 2;}
    double started=now_ms();
    t64_report r={0};
    for (int i=0;i<repeat;i++) {
        t64_canvas c={.rgb=buffer,.width=width,.height=height,.stride=width*3};
        if (t64_render_markdown_page(&c,md,len,page-1,&r,&pages)) {
            if (page>pages && pages) fprintf(stderr,"Page %zu is outside 1-%zu\n",page,pages);
            else fprintf(stderr,"Renderer error\n");
            free(md);free(buffer);return 2;
        }
    }
    double render_ms=(now_ms()-started)/(double)repeat;
    t64_canvas result={.rgb=buffer,.width=width,.height=height,.stride=width*3};
    if (save_png(output,&result)) {
        fprintf(stderr,"Could not write %s\n",output);free(md);free(buffer);return 2;
    }
    printf("HOST  %dx%d  pixels=%zu  rgb_buffer=%zu  "
           "render_avg_ms=%.3f  repeats=%d  lines=%zu  glyphs=%zu  "
           "clipped_runs=%zu  content_bottom=%d  overflows=%d",
           width,height,(size_t)width*height,total,render_ms,repeat,
           r.lines,r.glyphs,r.clipped_runs,r.bottom,r.overflows);
    if (pages>1) printf("  page=%zu/%zu",page,pages);
    putchar('\n');
    free(buffer);free(md);
    return r.overflows ? 3 : 0;
}
