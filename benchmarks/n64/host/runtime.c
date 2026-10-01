#include <libdragon.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *pack_path;
static FILE *dfs_file;

void t64_host_set_pack_path(const char *path)
{
    pack_path = path;
}

void debugf(const char *format, ...)
{
    char line[2048];
    va_list args;
    va_start(args, format);
    int count = vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    if (count < 0)
        return;
    line[sizeof(line) - 1u] = '\0';
    if (strncmp(line, "T64BENCH,", 9u) == 0) {
        fputs("T64HOST,", stdout);
        fputs(line + 9u, stdout);
    } else {
        fputs(line, stdout);
    }
    fflush(stdout);
}

void *malloc_uncached(size_t bytes)
{
    return malloc(bytes);
}

void free_uncached(void *pointer)
{
    free(pointer);
}

void *memalign(size_t alignment, size_t bytes)
{
    void *pointer = NULL;
    if (posix_memalign(&pointer, alignment, bytes) != 0)
        return NULL;
    return pointer;
}

int benchmark_dfs_init(void)
{
    return pack_path ? DFS_ESUCCESS : -1;
}

int dfs_rom_size(const char *name)
{
    (void)name;
    struct stat info;
    if (!pack_path || stat(pack_path, &info) != 0 || info.st_size > INT32_MAX)
        return -1;
    return (int)info.st_size;
}

int dfs_open(const char *name)
{
    (void)name;
    if (!pack_path || dfs_file)
        return -1;
    dfs_file = fopen(pack_path, "rb");
    return dfs_file ? 1 : -1;
}

int dfs_size(uint32_t handle)
{
    if (handle != 1u || !dfs_file)
        return -1;
    long original = ftell(dfs_file);
    if (original < 0 || fseek(dfs_file, 0, SEEK_END) != 0)
        return -1;
    long size = ftell(dfs_file);
    if (fseek(dfs_file, original, SEEK_SET) != 0 || size < 0 ||
        size > INT32_MAX)
        return -1;
    return (int)size;
}

int dfs_read(void *buffer, int size, int count, uint32_t handle)
{
    if (handle != 1u || !dfs_file || size < 0 || count < 0)
        return 0;
    return (int)fread(buffer, (size_t)size, (size_t)count, dfs_file);
}

int dfs_seek(uint32_t handle, int offset, int whence)
{
    if (handle != 1u || !dfs_file)
        return -1;
    return fseek(dfs_file, offset, whence) == 0 ? DFS_ESUCCESS : -1;
}

int dfs_close(uint32_t handle)
{
    if (handle != 1u || !dfs_file)
        return -1;
    int result = fclose(dfs_file);
    dfs_file = NULL;
    return result == 0 ? DFS_ESUCCESS : -1;
}

uint32_t get_memory_size(void)
{
    return 0u;
}

void sys_get_heap_stats(heap_stats_t *stats)
{
    if (stats) {
        stats->total = 0;
        stats->used = 0;
    }
}

struct mallinfo mallinfo(void)
{
    struct mallinfo stats = {0};
    return stats;
}
