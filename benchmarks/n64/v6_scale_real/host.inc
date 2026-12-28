int main(void)
{
    unsigned checks_done = 0;
    for (unsigned k = 0; k < sizeof shapes/sizeof *shapes; ++k) {
        const shape p = shapes[k];
        for (unsigned mode = 0; mode < 3; ++mode) {
            edge_fixture = mode == 2;
            make_fixture(p);
            repack(p);
            prepare(p);
            reference(p);
            if (!select_format(p,mode != 0))
                return 1;
            poison();
            for (unsigned i = 0; i < tile_count(p); ++i) {
                model_tile(p,i);
                reduce(p,i);
            }
            checks c = verify(p);
            if (c.raw || c.logits || c.guards)
                return 1;
            returned[0].words[0] ^= 1;
            returned[0].before[0] ^= 1;
            c = verify(p);
            if (c.raw != 1 || c.guards != 1)
                return 1;
            ++checks_done;
        }
    }
    printf("V6Q,HOST,checks=%u,ok=1\n",checks_done);
    return 0;
}
