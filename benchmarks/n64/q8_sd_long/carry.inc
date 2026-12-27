
#ifdef __mips__
static bool long_first;
#endif

static unsigned carry_skip(bool longer_first, unsigned low, unsigned band_bytes)
{
    return longer_first && band_bytes - low > low ? low : 0;
}

/* The upper carry leaves a hole at offset. Only a joined lower piece closes it. */
static unsigned joined_prefix(unsigned offset, unsigned end, unsigned bytes,
                              bool upper_piece_first, bool upper_already_joined)
{
    if (upper_piece_first)
        return offset;
    return upper_already_joined ? end : offset + bytes;
}
