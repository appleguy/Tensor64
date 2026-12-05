/* rsplib ABI: what every shell, driver and block agrees on. */
#ifndef RSPLIB_ABI_INC
#define RSPLIB_ABI_INC

/* DMEM, common to both shells */
#define RSPLIB_WORK_BYTES 0x200   /* driver work area at RSPLIB_WORK */
#define RSPLIB_STAGE      0x420   /* streamed input, up to 0x1000 */
#define RSPLIB_CMD_BYTES  24      /* rspq command size: six 32-bit args */

/* Sequencer shell DMEM (the CPU writes 0x000..0x1FF before each launch) */
#define SEQ_LIST     0x000        /* RDRAM address of 32 B command records */
#define SEQ_COUNT    0x004
#define SEQ_BLOB     0x008        /* RDRAM address of the page blob */
#define SEQ_STATUS   0x010        /* out: 1 = list finished */
#define SEQ_LOADS    0x014        /* out: page loads */
#define SEQ_IDX      0x018
#define SEQ_CUR      0x01C        /* page now in the window, -1 = none */
#define SEQ_REC      0x040        /* current record: u16 page, u16 PC, args */
#define SEQ_DESC     0x100        /* 16 B packer descriptors, up to 16 pages */
#define SEQ_WORK     0x220

#endif
