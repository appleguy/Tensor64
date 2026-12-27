// Short, directed tests before pricing the controller with the guest.
task follow_tests;
    int dest, good, previous_joins, stops, commands, expected;
    if (follow_mode != 4) $fatal(1, "FOLLOW_TEST requires FOLLOW=4");
    rset(6, 0); rset(16, 3); n64_reset = 1; #5000; unlock();
    card.lat = 500;
    for (int t = 0; t < 13; t++) begin
        dest = 'h02000000 + t*'h10000;
        previous_joins = joins;
        stops = card.stops;
        commands = card.cmds;
        good = 3;
        expected = 2;
        card.gap = (t == 1 || t == 10) ? 0 : 4;
        cnt_[0] = 2; cnt_[1] = (t == 3 || t == 10) ? 1 : 3; cnt_[2] = 2;
        lba_[0] = 70000 + 300*t;
        if (t == 11 || t == 12) lba_[0] = 32'h0001fffe;
        lba_[1] = lba_[0]+2;
        if (t == 12) begin lba_[1] = 32'h00010000; expected = 1; end
        lba_[2] = lba_[1]+cnt_[1];
        if (t == 2) begin lba_[2]++; expected = 1; end
        if (t == 3 || t == 10) expected = 0;
        if (t == 4) begin card.bad_crc = lba_[0]+1; good = 0; expected = 0; end
        if (t == 5) begin card.bad_crc = lba_[1]; good = 1; expected = 1; end
        if (t == 6) begin card.bad_crc = lba_[2]+1; good = 2; end
        if (t == 7) begin
            // -1 is the model's default fault LBA and also the last valid
            // sector in this wrap control. Move the sentinels off the path.
            card.no_resp = -2_000; card.no_data = -2_000; card.bad_crc = -2_000;
            lba_[0] = 32'hfffffffe; lba_[1] = 0; lba_[2] = 3;
            expected = 1;
        end
        pw32(32'h1FFF_0050, (t == 9) ? 32'h5351 : 32'h5353);
        if (t == 8) begin
            // A valid but unpublished successor cannot extend the read.
            expected = 1;
            job(0, dest); job(1, dest+1024); job(2, dest+2560);
            pw32(32'h1FFF_0054, 1);
            lwait(1000);
            if (ls[21:16] != 1 || card.stops != stops+1) $fatal(1, "tail escaped");
            pw32(32'h1FFF_0054, 3);
        end else jobs(dest, 3);
        lwait(5000);
        #10000;
        $display("FOLLOW_TEST,%0d,%h,%0d,%0d,%0d,%0d", t, ls, joins-previous_joins,
                 card.cmds-commands, card.stops-stops, lbad(dest, good));
        if (ls[21:16] != good || ls[30] != (good != 3) || ls[28] != (good != 3) ||
            lbad(dest, good) || card.illegal || card.crcerr || ram.viol || fails ||
            joins-previous_joins != expected || dut.sd_scb.clock_stop ||
            dut.sd_dma_scb.busy || dut.collect_pending || dut.sd_scb.dat_busy ||
            card.stops-stops != (good < 3 ? 1 : 3-expected-(t == 3 || t == 10)) ||
            (t == 10 && card.cmds-commands != 5))
            $fatal(1, "continuation test %0d failed", t);
        pw32(32'h1FFF_0050, 0);
    end
    $display("FOLLOW_TEST_DONE,13");
    // Cancel on both sides of a possible handoff. N64 reset and NMI are
    // synchronized from the actual pins. No direct clearing of card state.
    for (int k = 0; k < 8; k++) begin
        dest = 'h02100000 + k*'h10000;
        cnt_[0] = 2; cnt_[1] = 3; cnt_[2] = 2;
        lba_[0] = 80000 + 300*k; lba_[1] = lba_[0]+2; lba_[2] = lba_[1]+3;
        card.gap = (k & 1) ? 0 : 4;
        stops = card.stops;
        pw32(32'h1FFF_0050, 32'h5353);
        jobs(dest, 3);
        while (!(dut.sd_list_inst.matched && dut.sd_scb.clock_stop)) @(negedge clk);
        repeat (k/2 * 5) @(negedge clk);
        if (k & 1) n64_reset = 0; else n64_nmi = 0;
        #60000;
        $display("FOLLOW_CANCEL,%0d,%0d,%0d,%0d,%0d", k, dut.sd_list_inst.head,
                 card.stops-stops, dut.sd_list_inst.state, card.st);
        if (dut.sd_list_inst.on || dut.sd_list_inst.carried || dut.sd_list_inst.head > 1 ||
            dut.sd_list_inst.state != 0 || card.stops-stops != 1 || card.st != 0 ||
            dut.sd_scb.clock_stop || dut.sd_scb.dat_busy || dut.sd_scb.cmd_busy ||
            dut.sd_dma_scb.busy || dut.collect_pending || card.illegal || card.crcerr || ram.viol)
            $fatal(1, "cancel did not close %0d", k);
        n64_reset = 1; n64_nmi = 1; #5000; unlock();
        lrun(dest, 3); lwait(1000);
        if (ls != 32'h80030003 || lbad(dest, 3)) $fatal(1, "unclean recovery");
        pw32(32'h1FFF_0050, 0);
    end
    if ($test$plusargs("FOLLOW_TIMEOUT")) begin
        stops = card.stops;
        card.no_data = lba_[1];
        lrun('h02300000, 3);
        lwait(400000); #10000;
        $display("FOLLOW_TIMEOUT,%h,%0d", ls, card.stops-stops);
        if (!ls[30] || !ls[29] || ls[21:16] != 1 || card.stops-stops != 1 ||
            dut.sd_scb.clock_stop || dut.sd_scb.dat_busy || dut.sd_scb.cmd_busy ||
            dut.sd_dma_scb.busy || dut.collect_pending || lbad('h02300000, 1))
            $fatal(1, "unexpected timeout recovery");
        pw32(32'h1FFF_0050, 0);
    end
    if (card.illegal || card.crcerr || ram.viol || fails) $fatal(1, "unclean termination");
    $display("FOLLOW_CLEAN");
endtask
