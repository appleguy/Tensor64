static packet next_packet[STRIPS][TILES];

static void prepare_next(void)
{
    for (unsigned i = 0; i < PAYLOAD; ++i)
        current.vox[i] = payload_byte(i,true);
    pack_band(current.vox,next_packet);
}
