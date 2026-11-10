#ifndef T64_VISITOR_ASSETS_H
#define T64_VISITOR_ASSETS_H
#include "demo.h"
#ifdef VISITOR_VALIDATE_128
#define VISITOR_OUTPUT_CAP 128
#else
#define VISITOR_OUTPUT_CAP 64
#endif
static const demo_question visitor_menu[]={{"typed","",VISITOR_OUTPUT_CAP}};
static const demo_assets convention_assets={visitor_menu,1,"Type a question", "",0,0};
#endif
