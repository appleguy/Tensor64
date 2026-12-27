    static const uint32_t gates[] = {2150000, 2000000, 2252109, 2000000, 2000000,
                                    2000000, 2000000, 2000000, 2000000, 2000000};
    for (unsigned pos = 0; pos < WINDOWS_PER_BLOCK; ++pos)
        ok &= observation_target(pos) == gates[pos];

    static const uint32_t waits[] = {0, 1, 65535, 65536, 65537, 81919, 81920, 81921,
                                    147455, 147456, 147457, UINT32_MAX};
    static const uint32_t charge[] = {0, 65536, 147456};
    for (unsigned n = 6; n <= 8; ++n)
        for (unsigned clean = 0; clean < 4; ++clean)
            for (unsigned strikes = 0; strikes < 2; ++strikes)
                for (unsigned ready = 0; ready <= n; ++ready)
                    for (unsigned w = 0; w < sizeof(waits) / sizeof(waits[0]); ++w) {
                        uint32_t wait = waits[w];
                        if (ready == n && wait)
                            continue;
                        feedback_state in = {n, clean, strikes};
                        feedback_state fixed = feedback_after(in, ready, wait, false);
                        feedback_state next = feedback_after(in, ready, wait, true);
                        feedback_state expected = {n, 0, 0};
                        if (ready == n && n < 8) {
                            expected.clean = (clean + 1) % 4;
                            if (!expected.clean) {
                                ++expected.n;
                                expected.strikes = 1;
                            }
                        }
                        for (unsigned proposed = 6; proposed < n; ++proposed) {
                            if (proposed >= ready && wait > charge[8-proposed] - charge[8-n]) {
                                expected.n = strikes ? proposed : n;
                                expected.strikes = !strikes;
                                break;
                            }
                        }
                        ok &= fixed.n == 8 && !fixed.clean && !fixed.strikes &&
                              next.n == expected.n && next.clean == expected.clean &&
                              next.strikes == expected.strikes;
                        ++transitions;
                    }
