#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __mips__
#include <libdragon.h>
#include <fatfs/ff.h>
/* These headers come from the accepted Git inputs via stream.py. */
#define Q8_PI_PIPE_SD_MIXED
#define REPORT debugf
#else
#define REPORT printf
#endif
