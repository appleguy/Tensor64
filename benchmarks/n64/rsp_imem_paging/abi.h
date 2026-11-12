#ifndef T64_PAGING_ABI_H
#define T64_PAGING_ABI_H
/* Shared CPU/RSP contract. Byte offsets are in DMEM unless stated otherwise. */
#define PG_ABI_VERSION 1
#define PG_PAGE_COUNT 3
#define PG_WINDOW_OFFSET 0x300
#define PG_WINDOW_SIZE 0xd00
#define PG_WINDOW_SP 0x1300
#define PG_DMEM_BYTES 4096
#define PG_WORDS 64
#define PG_BLOB_BASE 0x00
#define PG_TABLE_BASE 0x04
#define PG_PAGE_INDEX 0x08
#define PG_KEY 0x0c
#define PG_BLOB_BYTES 0x10
#define PG_DESCRIPTOR 0x40
#define PG_ISSUE_CLOCK 0x60
#define PG_ENTRY_CLOCK 0x64
#define PG_LOAD_TICKS 0x68
#define PG_SIGNATURE 0x6c
#define PG_STATUS 0x70
#define PG_INPUT 0x100
#define PG_OUTPUT 0x300
#endif
