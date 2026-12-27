"""Opt-in elaboration of the adjacent-read experiment, leaving Image C intact."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def extend(name, body, change, *, address_plane=False):
    if address_plane and name == "memory_sdram.sv":
        code = body.decode().replace("\r\n", "\n")
        reference = "{sdram_ba, sdram_a} <="
        if code.count(reference) != 5:
            raise ValueError("unexpected SDRAM address assignments")
        # The reference output has no synthesis fanout. Keep it as a
        # simulation check against the original command decoder.
        start = code.index("    always_ff @(posedge clk)")
        end = code.index("    assign sdram_dq =", start)
        old = code[start:end]
        replacement = "    logic [14:0] expected_address;\n" + old.replace(reference, "expected_address <=")
        code = change(code, old, replacement)
        return change(code, "endmodule", (HERE/"address.svh").read_text()+"\nendmodule").encode()
    if name not in {"sd_scb.sv", "sd_top.sv", "sd_dat.sv", "top.sv", "sd_model.sv", "tb_chip.sv"}:
        return body
    code = body.decode().replace("\r\n", "\n")

    def replace(old, new):
        nonlocal code
        code = change(code, old, new)

    if name == "sd_scb.sv":
        replace("logic clock_stop;", "logic clock_stop, hold_last;")
        replace("output clock_stop,", "input hold_last,\n        output clock_stop,")
    elif name == "top.sv":
        replace("sd_list sd_list_inst (", """sd_list sd_list_inst (
        .clock_held(sd_scb.clock_stop),
        .hold_last(sd_scb.hold_last),""")
    elif name == "sd_dat.sv":
        # With no interblock gap, the next start token is already on the
        # pins when the external clock pauses. Preserve the last sample in
        # the existing input pipeline until its next internal rising edge.
        replace("logic [3:0] sd_dat_in;", "logic [3:0] sd_dat_in; logic preserve_sample;")
        replace("sd_dat_in <= sd_dat;", """preserve_sample <= !reset && sd_scb.clock_stop && sd_scb.hold_last;
        if (!preserve_sample) sd_dat_in <= sd_dat;""")
        replace("if ((blocks_remaining > 8'd0) && (sd_scb.rx_count > 11'd512)) begin",
                """if ((blocks_remaining > 8'd0 && sd_scb.rx_count > 11'd512) ||
                                (blocks_remaining == 0 && sd_scb.hold_last)) begin""")
        replace("if (sd_scb.dat_start_read || sd_scb.dat_start_write) begin",
                """if (!sd_scb.hold_last) sd_scb.clock_stop <= 0;
                    if (sd_scb.dat_start_read || sd_scb.dat_start_write) begin""")
    elif name == "sd_top.sv":
        replace("module sd_list (", "module sd_list (\n    input clock_held,\n    output hold_last,")
        replace("logic [24:0] timer;", "logic [24:0] timer;\n" + (HERE/"follow.svh").read_text())
        replace("ring_out <= ring[{head, word}];", "ring_out <= ring[ring_address];")
        replace("multi <= 1'b0;", "multi <= carried;")
        replace("multi <= (ring_out[11:4] != 8'd0);", "multi <= carried || (ring_out[11:4] != 8'd0);")
        replace("""                value <= multi ? 5'd18 : 5'd17;
                seq_reg <= 3'd5;
                seq_write <= 1'b1;""",
                """                if (!carried) begin
                    value <= multi ? 5'd18 : 5'd17;
                    seq_reg <= 3'd5;
                    seq_write <= 1'b1;
                end
                carried <= 0;""")
        replace("""                    if (!multi) head <= head + 6'd1;
                    state <= multi ? S_STOP : S_IDLE;""",
                """                    carried <= follow_now;
                    if (!multi || follow_now) head <= head + 6'd1;
                    state <= multi && !follow_now ? S_STOP : S_IDLE;""")
        # A command remains active while crossing the normally idle state.
        replace("head, state != S_IDLE && state != S_ERROR,",
                "head, (state != S_IDLE || carried) && state != S_ERROR,")
        replace("if (start && !off && (state == S_IDLE || state == S_ERROR))",
                "if (start && !off && !carried && (state == S_IDLE || state == S_ERROR))")
        replace("if (on && (state != S_IDLE) && (state < S_STOP)) begin",
                """carried <= 0;
            if (on && (state != S_IDLE || carried) && (state < S_STOP)) begin
                if (carried) multi <= 1;""")
        replace("{on, share_on, start, stop, seq_write} <= 5'd0;",
                "carried <= 0;\n            {on, share_on, start, stop, seq_write} <= 5'd0;")
    elif name == "sd_model.sv":
        # Service is indexed by descriptor, even when earlier stops vanish.
        replace("module sd_model(input ck,", "module sd_model(input [5:0] job, input ck,")
        replace("bit use_service = 0;", """bit use_service = 0;
    int paid = 0;
    int retained [0:43];
    bit calibrated = 0;
    int last_job = -1;
    initial void'($value$plusargs("RETAIN_PCT=%d", paid));""")
        replace("cnt = use_service ? service[stops] : lat;",
                "last_job = job; cnt = use_service ? service[job] : lat;")
        # Charge a fraction of original service once when the next block
        # resumes. This price is a sensitivity, not a card guarantee.
        replace("1: if (lba == no_data)", """1: if (last_job != job && use_service &&
                    (calibrated ? retained[job] > 0 : paid > 0)) begin
                last_job = job;
                cnt += (calibrated ? retained[job] : (service[job]*paid + 50)/100) - 1;
            end else if (lba == no_data)""")
    else:
        replace("sd_model card(.ck(sd_clk),", "sd_model card(.job(dut.sd_list_inst.head), .ck(sd_clk),")
        replace("task job(input int e,", """int follow_mode = 0;
    int follow_width = 11;
    int joins = 0;
    initial void'($value$plusargs("FOLLOW=%d", follow_mode));
    always @(negedge clk) if (dut.sd_list_inst.carried && dut.sd_list_inst.state == 0) begin
        joins++;
        $display("FOLLOW_JOIN,%0d,%0d", dut.sd_list_inst.head, cyc);
    end
    task job(input int e,""")
        replace("{20'd0, 8'(cnt_[e]-1), 4'd5};", """{20'd0, 8'(cnt_[e]-1), 4'd5};
        // 1 pairs adjacent 256s. 2 spans the center. 3 attempts every link in each window.
        h[1][12] = (follow_mode == 1 && e%follow_width inside {1,3,5,7}) ||
                   (follow_mode == 2 && e%follow_width inside {[1:7]}) ||
                   (follow_mode == 3 && e%follow_width != follow_width-1) || follow_mode == 4;""")
        replace("    gw_look = !$test$plusargs(\"SERIAL\");", """    gw_look = !$test$plusargs("SERIAL");
    if (card.paid < 0 || card.paid > 100 || follow_mode < 0 || follow_mode > 4)
        $fatal(1, "invalid continuation options");
    $display("FOLLOW_PLAN,%0d,%0d", follow_mode, card.paid);""")
        replace("card.stops != gw_width*gw_windows", "card.stops + joins != gw_width*gw_windows || card.cmds != 2*card.stops")
        replace("gw_width = gw_partition ? 10 : 11;", """gw_width = gw_partition ? 10 : 11;
    follow_width = gw_width;""")
        replace("    if (gw_work) $display", """    if ($value$plusargs("RETAIN_FILE=%s", service_name)) begin
        if (!card.use_service || card.paid || follow_mode != 2) $fatal(1, "invalid price source");
        f = $fopen(service_name, "r");
        if (!f) $fatal(1, "missing retained price file");
        for (int j = 0; j < (gw_full_profile ? gw_width*gw_windows : 22); j++) begin
            n = $fscanf(f, "%d %d", id, work_ticks);
            if (n != 2 || id != j || work_ticks < 0 || work_ticks > 100000)
                $fatal(1, "invalid retained price %0d", j);
            card.retained[j] = work_ticks;
            if (!gw_full_profile) card.retained[j+22] = work_ticks;
            $display("CARRIED_LAT,%0d,%0d", j, work_ticks);
        end
        $fclose(f);
        card.calibrated = 1;
    end
    if (gw_work) $display""")
        replace("if ($value$plusargs(\"GUEST=%s\", guest_file)) begin", """if ($test$plusargs("SAFE_TEST")) begin
            safe_tests();
            $finish;
        end else if ($test$plusargs("FOLLOW_TEST")) begin
            follow_tests();
            $finish;
        end else if ($value$plusargs("GUEST=%s", guest_file)) begin""")
        replace("    task share_tests;", (HERE/"follow_tests.svh").read_text()+"\n"
                + (HERE/"safe.svh").read_text()+"\n    task share_tests;")
    return code.encode()
