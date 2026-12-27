// Disarm during the CMD18 handoff. All external interventions use pins.
// This bench has no separate console-power signal. Holding the console's
// reset input low leaves the simulated cart clock and MCU path running.
task safe_tests;
    int dest, stops, old_commands, at_hold, fault_tick, watchdog;
    logic [15:0] seen;
    if (follow_mode != 4) $fatal(1, "SAFE_TEST requires FOLLOW=4");
    rset(6, 0); rset(16, 3); n64_reset = 1; #5000; unlock();
    card.lat = 500;
    for (int k = 0; k < 64; k++) begin
        dest = 'h02100000 + k*'h10000;
        cnt_[0] = 2; cnt_[1] = 3; cnt_[2] = 2;
        lba_[0] = 100000 + 300*k; lba_[1] = lba_[0]+2; lba_[2] = lba_[1]+3;
        card.gap = (k & 32) ? 0 : 4;
        stops = card.stops;
        arm((k & 16) ? 14 : 6);
        pwr(32'h1FFF_001C, 16'h540b);
        pw32(32'h1FFF_0050, 32'h5353);
        jobs(dest, 3);
        if (dut.n64_top_inst.n64_pi_inst.fast_mode != 2 ||
            dut.n64_top_inst.n64_pi_inst.fast_keep != ((k & 16) != 0) ||
            !dut.n64_top_inst.n64_trace_inst.on || !dut.sd_list_inst.on || !dut.share)
            $fatal(1, "missing initial arm %0d", k);

        // Prime the first lock halfword and latch the second PI address.
        // Time its /WR falling edge from the same command boundary as reset.
        if (k%4 == 2) begin
            pwr(32'h1FFF_0010, 16'hffff);
            paddr(32'h1FFF_0012);
        end
        watchdog = 0;
        while (!(dut.sd_list_inst.matched && dut.sd_scb.clock_stop)) begin
            @(negedge clk);
            if (++watchdog > 50000) $fatal(1, "could not reach hold %0d", k);
        end
        at_hold = cyc;
        repeat (((k/4)%4) * 5) @(negedge clk);
        fault_tick = cyc;
        case (k%4)
            0, 3: n64_reset = 0;
            1: n64_nmi = 0;
            2: begin
                adoe = 1; add = 16'hffff; wr = 0; pc(19); wr = 1;
                #4 adoe = 0; pc(4); aleh = 1; pc(8);
            end
        endcase
        #60000;
        if (k%4 == 3) #940000;
        $display("SAFE_CLEAR,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d", k, k%4,
                 (k&16) ? 14 : 6, fault_tick-at_hold, dut.sd_list_inst.head,
                 card.stops-stops, dut.sd_list_inst.state, card.st, dut.list_off);
        if (!dut.list_off || dut.sd_list_inst.on || dut.sd_list_inst.carried ||
            dut.sd_list_inst.share_on || dut.sd_list_inst.head > 1 || dut.sd_list_inst.state != 0 ||
            dut.n64_top_inst.n64_pi_inst.fast_mode || dut.n64_top_inst.n64_pi_inst.fast_keep ||
            dut.n64_top_inst.n64_pi_inst.fast_new || dut.n64_top_inst.n64_trace_inst.on ||
            dut.trace_write || card.stops-stops != 1 || card.st != 0 ||
            dut.sd_scb.clock_stop || dut.sd_scb.dat_busy || dut.sd_scb.cmd_busy ||
            dut.sd_dma_scb.busy || dut.collect_pending || card.illegal || card.crcerr || ram.viol)
            $fatal(1, "failed cancel %0d", k);
        n64_reset = 1; n64_nmi = 1; #5000;

        // Exercise stock firmware while locked, with no replacement of
        // the card's state or power, then check a standard PI ROM read.
        old_commands = card.cmds;
        lba_[0] = 4242 + k; cnt_[0] = 1;
        rset(23, 32'h5); rset(24, 32'h0100_0000); rset(25, 512); rset(26, 5);
        rset(17, lba_[0]); rset(18, 17);
        do rget(23, q); while (q[12]);
        do rget(26, q); while (q[3]);
        rget(23, q);
        if (q[13] || lbad(27'h100_0000, 1) || card.cmds != old_commands+1 || !dut.list_off)
            $fatal(1, "firmware recovery %0d %h", k, q);
        // A rising /NMI selects the stock bootloader when skip is clear.
        // Verify that mapping before the MCU returns PI to cartridge SDRAM.
        rget(6, q);
        if (q[3:0] != (k%4 == 1)) $fatal(1, "stock mapping %0d %h", k, q);
        if (k%4 == 1) begin
            prd(32'h1000_0400, seen);
            if (seen !== {fl.mem[24'he00400], fl.mem[24'he00401]})
                $fatal(1, "bootloader read %0d %h", k, seen);
            rset(6, 0);
        end
        prd(32'h1100_0000, seen);
        if (seen !== {card.data(lba_[0], 0), card.data(lba_[0], 1)})
            $fatal(1, "stock read %0d %h", k, seen);
        unlock();
        prd32(32'h1FFF_0040, q);
        if (q[31:16] != 16'h5b00) $fatal(1, "unexpected automatic FAST rearm");
        prd32(32'h1FFF_0050, ls);
        if (ls[31] || ls[15]) $fatal(1, "automatic list rearm");
        prd(32'h1FFF_001C, seen);
        if (seen[15]) $fatal(1, "automatic recorder rearm");
        // A fresh explicit request must still launch and terminate normally.
        lba_[0] = 100000 + 300*k; cnt_[0] = 2;
        arm(6);
        lrun(dest, 3); lwait(1000);
        if (ls != 32'h80030003 || lbad(dest, 3) || card.illegal || card.crcerr || ram.viol)
            $fatal(1, "explicit rearm failed");
        pw32(32'h1FFF_0050, 0);
        arm(0);
        $display("SAFE_REARM,%0d,%0d,%0d,%0d", k, card.cmds-old_commands, ls, card.stops-stops);
    end
    if (fails) $fatal(1, "bench failed");
    $display("SAFE_CLEAN,64");
endtask
