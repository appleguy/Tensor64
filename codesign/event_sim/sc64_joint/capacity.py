"""Offline Image C build options shared by the pin bench and the PAR-only worker.

Use the existing local fit driver and its pinned native worker. No programmer,
package builder, live-device helper or firmware update is used here.
"""
import argparse
import ast
import inspect
from pathlib import Path
import re
import runpy
import subprocess
import sys


OPTIONS = ("stock", "short", "quiet", "quiet-short", "decode", "decode-short",
           "quiet-decode", "quiet-decode-short", "state-decode", "state-decode-short",
           "state-window-decode-short", "state-time-decode-short", "state-pack-decode-short",
           "state-pack-loss-decode-short", "state-phase-decode-short", "stage-decode", "word-decode",
           "word-window-decode", "stage-window-decode", "word-decode-short",
           "word-stage-decode-short", "word-adjacent-decode", "word-bytes-decode",
           "word-pending-decode", "word-pending-decode-short",
           "word-pair-decode", "word-pair-decode-short")


def edits(option):
    """Return exact, non-overlapping changes for each original Image C source."""
    if option not in OPTIONS:
        raise ValueError(option)
    if option.startswith("word-pair-"):
        if __package__:
            from . import word_pair
        else:
            import word_pair
        plan = edits("decode-short" if option.endswith("-short") else "decode")
        cpu = "n64/n64_cic.sv"
        plan[cpu] = word_pair.edits(edits("word-decode")[cpu])
        return plan
    if option in ("word-pending-decode", "word-pending-decode-short"):
        plan = edits("decode-short" if option.endswith("-short") else "decode")
        cpu = "n64/n64_cic.sv"
        (read, _), remove = edits("word-decode")[cpu]
        pending = Path(__file__).with_name("word_pending.svh").read_text().rstrip()
        plan[cpu] = [(read, pending), remove]
        return plan
    if option == "word-bytes-decode":
        # Keep both write strobes of the reference bus. The output bus is
        # unobserved on a store, so the two ports can point at separate
        # locations without a read-during-write dependency.
        plan = edits("decode")
        cpu = "n64/n64_cic.sv"
        (read, _), (store, _) = edits("word-decode")[cpu]
        plan[cpu] = [
            (read, """    wire ram_store = dbus_cycle && dbus_write && dbus_addr[31:30] == 2'b10;
    wire [8:0] ram_read_index = ram_addr ^ {8'd0, ram_store};
""" + read.replace("ram[ram_addr]", "ram[ram_read_index]")),
            (store, store.replace("ram[ram_addr]", "ram[dbus_addr[10:2]]")),
        ]
        return plan
    if option == "word-adjacent-decode":
        plan = edits("word-decode")
        plan["n64/n64_cic.sv"].extend([
            ("""    // on ACK. Instruction and data transactions do not overlap. Keep the
    // read output stable on a store to avoid same-address RAM collision.""",
             """    // on ACK. A write has no returned value and no simultaneous fetch.
    // On that edge, point the unused read port at the other word of the
    // aligned pair. The merged bytes still come from the preceding read."""),
            ("""    always_ff @(posedge clk) begin
        if (!ram_store) ram_output <= ram[ram_addr];""",
             """    wire [8:0] ram_read_index = ram_addr ^ {8'd0, ram_store};
    always_ff @(posedge clk) begin
        ram_output <= ram[ram_read_index];"""),
        ])
        return plan
    if option in ("word-decode-short","word-stage-decode-short"):
        # These edits belong to separate modules. Keep the predecode only once.
        plan=edits("decode-short")
        cpu="n64/n64_cic.sv"
        plan[cpu]=edits("word-decode")[cpu]
        if option=="word-stage-decode-short":
            plan.update(edits("stage-decode"))
        return plan
    if option in ("word-window-decode","stage-window-decode"):
        if __package__:
            from .pi_window import window_edits
        else:
            from pi_window import window_edits
        return {**edits(option.replace("-window","")),"n64/n64_pi.sv":window_edits()}
    if option == "state-phase-decode-short":
        if __package__:
            from .sd_phases import instrument
        else:
            from sd_phases import instrument
        return instrument(edits("state-pack-loss-decode-short"))
    files = {}
    if option.startswith("quiet"):
        # Disconnect the trace writer, not trace_off (also the list disarm).
        ports = {"status": "trace_status", "mem_write": "trace_write",
                 "mem_address": "trace_address", "mem_wdata": "trace_wdata"}
        files["n64/n64_top.sv"] = [
            (f".{port}({net})", f".{port}()") for port, net in ports.items()
        ] + [("    n64_trace n64_trace_inst (", """    assign trace_status = 16'b0;
    assign trace_write = 1'b0;
    assign trace_address = 13'b0;
    assign trace_wdata = 16'b0;
    n64_trace n64_trace_inst (""")]
    if option.endswith("short"):
        # Drop the 0x3000..0x37ff bank. The bus still acknowledges holes
        # with zero data. The 0x2a00 SD init scratch stays addressable.
        files["memory/memory_bram.sv"] = [
            ("sel[2] = bram_page && (mem_bus.address[13:11] == 3'b110);", "sel[2] = 1'b0;"),
        ]
        if not option.startswith("quiet"):
            # Stop before starting an incomplete two-halfword event.
            files["n64/n64_profiler.sv"] = [("13'h1BFF", "13'h17FF"), ("13'h1C00", "13'h1800")]
    if option.startswith("state-"):
        # Preserve native marker and SD records. Refuse requests that need PI
        # detail so clients cannot take a partial capture for a complete one.
        files.setdefault("n64/n64_profiler.sv", []).extend([
            ("wire pi_event = on && ((burst_on && (latch || burst_end)) || (rd && gap_hit));",
             "wire pi_event = 1'b0;\n    assign {wide, burst_on, gap_on} = 3'b0;"),
            ("{wide, burst_on, sd_on, gap_on, slow, on} <= wdata[5:0];", """sd_on <= wdata[3];
            slow <= wdata[1];
            on <= wdata[0] && !(wdata[4] || wdata[2]);"""),
            ("lost <= 1'b0;", "lost <= wdata[0] && (wdata[4] || wdata[2]);"),
        ])
    if option == "state-window-decode-short":
        # Only this explicit request leases another 2 KiB below 0x1000.
        # Plain 0x540b, rejected PI controls, disarm and reset keep 0x0800.
        files["n64/n64_profiler.sv"].append((
            "            index <= 13'h0800;",
            "            index <= (wdata[7:0] == 8'h4B) ? 13'h0400 : 13'h0800;"))
    if option == "state-time-decode-short":
        # 0x548b is opt-in. Its first slot is left untouched so the caller
        # can distinguish this decoder from one that ignores control bit 7.
        files["n64/n64_profiler.sv"].extend([
            ("logic [12:0] ticks;", "logic [14:0] ticks;\n    logic time15;"),
            ("wire time_due = &ticks[12:4];",
             "wire time_due = (&ticks[12:4]) && (!time15 || (&ticks[14:13]));"),
            ("ticks <= ticks + 13'd1;", "ticks <= ticks + 15'd1;"),
            ("ticks <= {12'd0, tick};", "ticks <= {14'd0, tick};"),
            ("{pi_type, ticks}", "{pi_type, ticks[12:0]}"),
            ("{3'd4, ticks}", "time15 ? {1'b1, ticks} : {3'd4, ticks[12:0]}"),
            ("{3'd5, ticks}", "time15 ? {1'b0, ticks} : {3'd5, ticks[12:0]}"),
            ("{3'd0, ticks}", "time15 ? {1'b0, ticks} : {3'd0, ticks[12:0]}"),
            ("value <= 16'd0;", "value <= time15 ? 16'h0010 : 16'd0;"),
            ("            index <= 13'h0800;",
             """            time15 <= (wdata[7:0] == 8'h8B);
            index <= (wdata[7:0] == 8'h8B) ? 13'h0802 : 13'h0800;"""),
            ("ticks <= 13'd0;", "ticks <= 15'd0;"),
        ])
    if option in ("state-pack-decode-short","state-pack-loss-decode-short"):
        # One 16-bit word for normal SD levels and pads. Keep complete
        # marker and exceptional SD values in legacy two-word entries.
        files["n64/n64_profiler.sv"].extend([
            ("logic second;", "logic second;\n    logic packed_sd;"),
            ("wire take = on && !full && !mem_write && !second;",
             """// Full is registered. A one-word write can reach the
    // penultimate limit before full asserts. Never start a partial pair.
    wire take = on && !full && !mem_write && !second && (index != 13'h17FF);"""),
            ("mem_wdata <= {3'd5, ticks};",
             """if (packed_sd && !sd_now[3] && !sd_now[2]) begin
                    mem_wdata <= {1'b0, sd_now[1:0], ticks};
                    second <= 1'b0;
                end else begin
                    mem_wdata <= {3'd5, ticks};
                end"""),
            ("mem_wdata <= {3'd0, ticks};",
             """mem_wdata <= {packed_sd ? 3'd6 : 3'd0, ticks};
                second <= !packed_sd;"""),
            ("            index <= 13'h0800;",
             """            packed_sd <= (wdata[7:0] == 8'hCB);
            index <= (wdata[7:0] == 8'hCB) ? 13'h0804 : 13'h0800;"""),
        ])
    if option == "state-pack-loss-decode-short":
        # A sampled input changes again before the writer could consume
        # it. Report exactly that transition, not mere writer contention.
        # A waiting marker outranks a pending SD update. Record overrun
        # separately from full, which already invalidates a capture.
        files["n64/n64_profiler.sv"].append(("        if (on && marker_write) begin",
             """        if (packed_sd && on && !full) begin
            if ((sd_now != sd_last) && (sd != sd_now) && (!take || marker_pending))
                lost <= 1'b1;
            if (marker_write && marker_pending && !take) lost <= 1'b1;
            if (tick && (&ticks) && !take) lost <= 1'b1;
        end
        if (on && marker_write) begin"""))
    if "decode" in option.split("-"):
        # Decode the SPI byte already consumed on the same edge as reg_read.
        # Subsequent reads in the frame use the incremented address. Neither
        # the readback capture cycle nor the MCU-write/list arbitration moves.
        registers = """MEM_ADDRESS MEM_SCR USB_SCR USB_DMA_ADDRESS USB_DMA_LENGTH
            USB_DMA_SCR CFG_SCR CFG_DATA_0 CFG_DATA_1 CFG_CMD CFG_IDENTIFIER
            FLASH_SCR RTC_SCR RTC_TIME_0 RTC_TIME_1 SD_SCR SD_ARG SD_CMD
            SD_RSP_0 SD_RSP_1 SD_RSP_2 SD_RSP_3 SD_DAT SD_DMA_ADDRESS
            SD_DMA_LENGTH SD_DMA_SCR VENDOR_SCR VENDOR_DATA DEBUG_0 DEBUG_1
            CIC_0 CIC_1 AUX""".split()
        changes = [("    // Register read logic", """    // Register read logic
    logic [39:0] read_select;
    wire [7:0] request_address = (phase == PHASE_ADDRESS) ? rdata : address;
    always_ff @(posedge clk) begin
        if (data_ready && cmd == CMD_REG_READ) begin
            for (int i = 0; i < 40; i++)
                read_select[i] <= (request_address == 8'(i));
        end
    end"""), ("            case (address)", "            case (1'b1) // synthesis parallel_case")]
        changes.extend((f"                REG_{name}: begin\n                    reg_rdata <=",
                        f"                read_select[REG_{name}]: begin\n                    reg_rdata <=")
                       for name in registers)
        files["mcu/mcu_top.sv"] = changes
    if option == "word-decode":
        files["n64/n64_cic.sv"] = [
            ("""    always_ff @(posedge clk) begin
        ram_output <= ram[ram_addr];
        ibus_ack <= ibus_cycle && !ibus_ack;
    end""",Path(__file__).with_name("word_ram.svh").read_text().rstrip()),
            ("""                2'b10: begin
                    if (dbus_wmask[0]) ram[ram_addr][7:0] <= dbus_wdata[7:0];
                    if (dbus_wmask[1]) ram[ram_addr][15:8] <= dbus_wdata[15:8];
                    if (dbus_wmask[2]) ram[ram_addr][23:16] <= dbus_wdata[23:16];
                    if (dbus_wmask[3]) ram[ram_addr][31:24] <= dbus_wdata[31:24];
                end

""", ""),
        ]
    if option == "stage-decode":
        files["mcu/mcu_top.sv"].extend([
            ("    logic [8:0] mem_counter;",
             "    logic [8:0] mem_counter;\n\n" + Path(__file__).with_name("stage.svh").read_text()),
            ("""            if (mem_read) begin
                mem_rdata <= mem_buffer[{address, mem_word_select}];
            end

            if (mem_write) begin
                mem_buffer[{address, mem_word_select}] <= mem_wdata;
            end

""", ""),
            ("""                if (!mem_bus.request) begin
                    mem_bus.request <= 1'b1;
                    mem_bus.wdata <= mem_buffer[mem_counter];""",
             """                if (!mem_bus.request && !(mem_read && mem_bus.write)) begin
                    mem_bus.request <= 1'b1;"""),
            ("""                    if (!mem_bus.write) begin
                        mem_buffer[mem_counter] <= mem_bus.rdata;
                    end
""", ""),
        ])
    return files


def modify(name, text, option):
    for file, pairs in edits(option).items():
        if Path(file).name == name:
            # Match Path.read_text() in the PAR worker for original CRLF files.
            text = text.replace("\r\n", "\n")
            for old, new in pairs:
                if text.count(old) != 1:
                    raise ValueError(f"{file}: unexpected anchor {old!r}")
                text = text.replace(old, new)
    return text


def bench(text, option):
    """Adapt buffer limits in the existing mocked firmware and pin checks."""
    if option not in OPTIONS:
        raise ValueError(option)
    # Compare each register to the corresponding word in a sequential read.
    # Include holes, the first address after wrapping, and the SCv2 identifier.
    anchor = '        son(); xb(0, g); xb(0, g); soff();'
    if text.count(anchor) != 1:
        raise ValueError("missing SPI ID test")
    text = text.replace(anchor, """        if ($test$plusargs("READBACK")) begin
            logic [31:0] single [0:255];
            logic [31:0] chained;
            int mismatches;
            mismatches = 0;
            rset(0, 32'h00123456);
            for (int j = 0; j < 256; j++) rget(8'(j), single[j]);
            ok("address retained", single[0] === 32'h00123456);
            ok("SCv2", single[10] === 32'h53437632);
            son(); xb(1, g); xb(0, g);
            for (int j = 0; j <= 256; j++) begin
                for (int n = 0; n < 4; n++) begin
                    xb(0, g);
                    chained[8*n +: 8] = g;
                end
                if (chained !== single[j & 255]) mismatches++;
                if ((j == 11 || (j >= 27 && j <= 32) || (j >= 40 && j <= 255))
                        && chained !== 0) mismatches++;
                if (j < 40 || j == 256) $display("REG,%0d,%h,%h", j, single[j&255], chained);
            end
            soff();
            ok("257 sequential reads match incl. zero holes and wrap", mismatches == 0);
            $display("READBACK_DONE fails=%0d cycles=%0d digest=%h", fails, cyc, h);
            $finish;
        end
""" + anchor)
    checks = []
    if option.endswith("short"):
        for old, new, count in [
            ("k < 14;", "k < 12;", 2), ("i < 14336;", "i < 12288;", 1),
            ("buffer 14 KiB by", "buffer 12 KiB by", 2),
            ("k < 10; k++) mwr", "k < 8; k++) mwr", 1),
            ("16'hFC00", "16'hF800", 1), ("32'h0500_3400", "32'h0500_2C00", 2),
        ]:
            if text.count(old) != count:
                raise ValueError(f"buffer test changed at {old!r}")
            text = text.replace(old, new)
        checks.append("""        pwr(32'h1ffe_2ffe, 16'habc1);
        pwr(32'h1ffe_3000, 16'h55aa);
        pwr(32'h1ffe_37fe, 16'ha55a);
        prd(32'h1ffe_3000, h16);
        ok("first retired halfword reads zero", h16 === 0);
        prd(32'h1ffe_37fe, h16);
        ok("last retired halfword reads zero", h16 === 0);
        prd(32'h1ffe_2ffe, h16);
        ok("last retained halfword survives", h16 === 16'habc1);""")
    if option.startswith("quiet"):
        checks.append("""        pwr(32'h1ffe_1000, 16'ha392);
        pw32(32'h1fff_001c, 32'h541d_8281);
        burst(32'h1012_3800, 64, 20, 30);
        prd(32'h1fff_001c, st);
        ok("absent recorder cannot arm", st === 0);
        prd(32'h1ffe_1000, h16);
        ok("former recorder range remains writable", h16 === 16'ha392);""")
    if option.startswith("state-"):
        # Use the 10 ns timer for the short marker test and the 320 ns
        # resolution of the guest's 0x0b control for the saturation test.
        checks.append("""        pw32(32'h1FFF_001C, 32'h5411_0000);
        prd(32'h1FFF_001C, st);
        ok("unsupported PI burst rejected", st === 16'h4800);
        pw32(32'h1FFF_001C, 32'h5405_0000);
        prd(32'h1FFF_001C, st);
        ok("unsupported PI gap rejected", st === 16'h4800);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFF_001C, st);
        ok("trace off clears rejection", st === 16'h0800);""")
        for old, new in [
            ("32'h541D_0000); pwr(", "32'h5409_0000); pwr("),
            ("lastgap >= 53 && lastgap <= 56 && lastend == 64",
             "typ[1] == 0 && typ[2] == 0 && typ[3] == 0"),
            ("trace gap of 34 PI clocks reads %0d clocks (54 expected), 128 halfword burst end reads %0d",
             "state trace has no PI events, gap %0d end %0d"),
            ("32'h541D_0000); for (int i = 0; i < 1400; i++) burst(32'h1000_0000 + i*64, 8, -1, 0);",
             "32'h540B_0000); for (int i = 0; i < 2600; i++) pwr(32'h1FFF_001E, 16'(i));"),
        ]:
            if text.count(old) != 1:
                raise ValueError(f"unexpected trace stimulus {old!r}")
            text = text.replace(old, new)
    if option == "state-window-decode-short":
        checks.append("""        pwr(32'h1FFE_07FE, 16'ha950);
        pwr(32'h1FFE_0800, 16'h2833);
        pw32(32'h1FFF_001C, 32'h540B_0000);
        prd(32'h1FFF_001C, st);
        ok("legacy origin and initial marker", st === 16'h8802);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_0800, h16);
        ok("legacy leaves lower window alone", h16 === 16'h2833);
        pwr(32'h1FFF_001C, 16'h544B);
        prd(32'h1FFF_001C, st);
        ok("opt-in origin", st === 16'h8400);
        for (int i=0; i<2600; i++) pwr(32'h1FFF_001E, 16'(i));
        prd(32'h1FFF_001C, st);
        ok("opt-in full without loss", st === 16'hB800);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_07FE, h16);
        ok("opt-in lower guard", h16 === 16'ha950);
        prd(32'h1FFE_0802, h16);
        ok("opt-in first marker", h16 === 0);
        prd(32'h1FFE_2FFE, h16);
        ok("opt-in last marker", h16 === 16'd2559);
        prd(32'h1FFF_001C, st);
        ok("opt-in disarm restores origin", st === 16'h0800);""")
    if option == "state-time-decode-short":
        checks.append("""        pwr(32'h1FFE_1000, 16'ha950);
        pwr(32'h1FFE_1002, 16'h28aa);
        pwr(32'h1FFF_001C, 16'h548B);
        prd(32'h1FFF_001C, st);
        ok("time15 origin", st === 16'h8802);
        #3000000; pwr(32'h1FFF_001E, 16'hffff);
        #11000000; pwr(32'h1FFF_001E, 16'h0010);
        prd(32'h1FFF_001C, st);
        ok("time15 exactly one pad", st === 16'h8808);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_1004, h16);
        ok("time15 marker above 8191", h16[15] && h16[14:0]>8191 && h16[14:0]<16384);
        prd(32'h1FFE_1006, h16);
        ok("time15 arbitrary marker", h16 === 16'hffff);
        prd(32'h1FFE_1008, h16);
        ok("time15 pad delta", !h16[15] && h16[14:0]>=32752);
        prd(32'h1FFE_100A, h16);
        ok("time15 pad token", h16 === 16'h0010);
        prd(32'h1FFE_100C, h16);
        ok("time15 marker flag", h16[15]);
        prd(32'h1FFE_100E, h16);
        ok("time15 marker equals pad token", h16 === 16'h0010);
        pwr(32'h1FFF_001C, 16'h548B);
        for (int i=0; i<2100; i++) pwr(32'h1FFF_001E, 16'(i));
        prd(32'h1FFF_001C, st);
        ok("time15 full", st === 16'hB800);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_1000, h16);
        ok("time15 header guard", h16 === 16'ha950);
        prd(32'h1FFE_1002, h16);
        ok("time15 value guard", h16 === 16'h28aa);
        prd(32'h1FFE_2FFE, h16);
        ok("time15 last marker", h16 === 16'd2046);
        prd(32'h1FFF_001C, st);
        ok("time15 disarm restores origin", st === 16'h0800);""")
    if option in ("state-pack-decode-short","state-pack-loss-decode-short","state-phase-decode-short"):
        checks.append("""        pwr(32'h1FFE_1006, 16'h4477);
        pwr(32'h1FFE_2FFE, 16'h9c4f);
        pwr(32'h1FFF_001C, 16'h54CB);
        prd(32'h1FFF_001C, st);
        ok("packed origin", st === 16'h8804);
        #3000000; pwr(32'h1FFF_001E, 16'hffff);
        prd(32'h1FFF_001C, st);
        ok("packed one pad and marker", st === 16'h8807);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_1008, h16);
        ok("packed pad", h16[15:13]==6 && h16[12:0]>=8176);
        prd(32'h1FFE_100A, h16);
        ok("packed odd marker header", h16[15:13]==4);
        prd(32'h1FFE_100C, h16);
        ok("packed arbitrary marker", h16 === 16'hffff);
        pwr(32'h1FFF_001C, 16'h54CB);
        #3000000;
        for (int i=0; i<2100; i++) pwr(32'h1FFF_001E,16'(i));
        prd(32'h1FFF_001C, st);
        ok("packed odd full", st === 16'hB7FF);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_2FFC, h16);
        ok("packed last odd marker", h16 === 16'd2044);
        prd(32'h1FFE_2FFE, h16);
        ok("packed no partial pair", h16 === 16'h9c4f);
        pwr(32'h1FFF_001C, 16'h54CB);
        for (int i=0; i<2100; i++) pwr(32'h1FFF_001E,16'(i));
        prd(32'h1FFF_001C, st);
        ok("packed even full", st === 16'hB800);
        pwr(32'h1FFF_001C, 16'h5400);
        prd(32'h1FFE_2FFE, h16);
        ok("packed last even marker", h16 === 16'd2045);
        prd(32'h1FFE_1006, h16);
        ok("packed lower guard", h16 === 16'h4477);
        prd(32'h1FFF_001C, st);
        ok("packed disarm origin", st === 16'h0800);
        pw32(32'h1FFF_001C, 32'h54CB_3210);
        n64_reset=0; #3000; n64_reset=1; #5000; unlock();
        prd(32'h1FFF_001C, st);
        ok("packed console reset", !st[15]);
        pwr(32'h1FFF_001C, 16'h5400);""")
    if checks:
        before = '        void\'($value$plusargs("TRACE=%d", TRACE));'
        if text.count(before) != 1:
            raise ValueError("missing trace test")
        text = text.replace(before, "        if (BUF != 0) begin\n" +
                            "\n".join(checks) + "\n        end\n" + before)
    return "`define HAVE_KEEP\n" + text


def build_plan(fpga, option):
    plan = {}
    for rel, pairs in edits(option).items():
        src = fpga / "rtl-e" / rel
        modify(src.name, src.read_text(), option)
        original = subprocess.check_output(["zhash", str(src)], text=True).split()[0]
        plan[rel] = (original, pairs)
    return plan


def sample25(name, data, change, shared=False):
    """Delay only the receive-state enable one core cycle at 25 MHz."""
    if name == "top.sv" and shared:
        marker = "wire share, collect_pending, burst_request, burst_ok, burst_take;"
        return change(data.decode(), marker, marker+"\n    assign sd_scb.list_rx = share;").encode()
    if name == "sd_scb.sv":
        body = data.decode()
        if shared:
            body = change(body, "interface sd_scb ();", "interface sd_scb ();\n    logic list_rx;")
        inputs = "clock_mode, list_rx" if shared else "clock_mode"
        return change(body, "    modport dat (",
                      "    modport dat (\n        input "+inputs+",").encode()
    if name != "sd_dat.sv":
        return data
    delay = "(sd_scb.clock_mode == 2'd2)"
    registers = """    // DAT state
    logic previous_rise;
    always_ff @(posedge clk) previous_rise <= sd_clk_rising;"""
    if shared:
        # Pin the selection to this read. In particular, disarm during a
        # held clock must not move the aperture on the last live transfer.
        registers += """
    logic shared_late;
    always_ff @(posedge clk) begin
        if (reset || sd_scb.dat_stop) shared_late <= 1'b0;
        else if (sd_scb.dat_start_read)
            shared_late <= sd_scb.list_rx && (sd_scb.clock_mode == 2'd2);
    end"""
        delay = "shared_late"
    text = change(data.decode(), "    // DAT state", registers +
                  f"\n    wire rx_sample = {delay} ? previous_rise : sd_clk_rising;")
    # Modify RX_WAIT and RX in both next-state and data-shift blocks.
    # Keep transmission, response token, CRC engine and command edges.
    anchors = re.findall(r"^ +STATE_RX(?:_WAIT)?: begin(?:(?!^ +STATE_).)*?if \(sd_clk_rising\) begin",
                         text, re.M | re.S)
    if len(anchors) != 4:
        raise ValueError("unexpected read sampling sites")
    for old in anchors:
        # Include the following action in case the same label occurs in
        # both process blocks with an identical whitespace suffix.
        at = text.index(old)
        block = text[at:text.index("\n", at+len(old)+1)]
        text = change(text, block, block.replace("if (sd_clk_rising)", "if (rx_sample)"))
    return text.encode()


def dq_pads(name, data, change):
    """Allow MachXO2 SDRAM tristate control flops to pack into individual PIOs."""
    if name != "memory_sdram.sv":
        return data
    text = change(data.decode(), "logic sdram_dq_output_enable;",
                  "logic [15:0] sdram_dq_output_enable /* synthesis syn_preserve=1 */;")
    text = change(text, "sdram_dq_output_enable <= 1'b0;", "sdram_dq_output_enable <= 16'd0;")
    text = change(text, "sdram_dq_output_enable <= (sdram_next_cmd == CMD_WRITE);",
                  "sdram_dq_output_enable <= {16{(sdram_next_cmd == CMD_WRITE)}};")
    text = change(text, "assign sdram_dq = sdram_dq_output_enable ? sdram_dq_output : 16'hZZZZ;",
                  """for (genvar pad = 0; pad < 16; pad++) begin : dq_driver
        assign sdram_dq[pad] = sdram_dq_output_enable[pad] ? sdram_dq_output[pad] : 1'bZ;
    end""")
    return text.encode()


def add_follow(plan, fpga, extend, phase=False, local_dq=False, *, address_only=False):
    """Compose the same command and SDRAM path as sc64_tail's pin model."""
    for name in ("sd/sd_scb.sv", "sd/sd_dat.sv", "sd/sd_top.sv", "top.sv",
                 "memory/memory_sdram.sv"):
        if (extend is None or address_only) and name != "memory/memory_sdram.sv":
            continue
        if name in plan:
            raise ValueError(f"conflicting edits to {name}")
        p = fpga / "rtl-e" / name
        edits = []

        def change(text, old, new):
            if text.count(old) != 1:
                raise ValueError(f"unexpected input {name}")
            edits.append((old, new))
            return text.replace(old, new)

        body = p.read_bytes()
        if extend is not None:
            body = extend(p.name, body, change, address_plane=True)
        if phase:
            body = sample25(p.name, body, change, shared=phase == 'shared')
        if local_dq:
            dq_pads(p.name, body, change)
        plan[name] = subprocess.check_output(["zhash", str(p)], text=True).split()[0], edits


def route(driver, option, tag, start, follow=False, phase=False, local_dq=False, address=False):
    """Use the existing native worker's read-only mounts, lock, and release profile."""
    if not re.fullmatch(r"t64-space-[a-z0-9-]{1,37}", tag):
        raise ValueError("expected a new t64-space- tag")
    fit = runpy.run_path(str(driver))
    fpga = fit["FPGA"]
    plan = build_plan(fpga, option)
    if follow or local_dq or address:
        add_follow(plan, fpga, fit["extend"] if follow or address else None,
                   phase=phase, local_dq=local_dq, address_only=address and not follow)
    # The project-local driver supplies the approved tool image and license mount.
    # Keep host configuration in that workspace, outside the public bench.
    config = ast.parse((fpga / "tool/flux_build.py").read_text())
    attrs = {a.targets[0].id: ast.unparse(a.value) for a in ast.walk(config)
             if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name)
             and a.targets[0].id in ("HOME", "BASE", "IMAGE", "PROJECT", "license_path")}
    header = "from pathlib import Path\n" + "".join(
        f"{k} = {attrs[k]}\n" for k in ("HOME", "BASE", "PROJECT"))
    worker = f"dict(image={attrs['IMAGE']}, license={attrs['license_path']})"
    program = header + inspect.getsource(fit["route"]) + f"\nplan = {plan!r}\n"
    if option.startswith("word-pair-"):
        if __package__:
            from . import word_pair
        else:
            import word_pair
        program += inspect.getsource(word_pair.init_fields) + inspect.getsource(word_pair.native_init)
        program += '\nnative_init(plan, Path("sw/cic/build/cic.mem"))\n'
    program += f"\nraise SystemExit(route({worker}, plan, {tag!r}, {start}))\n"
    return subprocess.run(["fleet-ssh", "-C", fit["BASE"], "flux", "python3 -IB -"],
                          input=program, text=True).returncode


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("driver", type=Path, help="existing local Image C fit-continuation.py")
    cli.add_argument("option", choices=OPTIONS)
    cli.add_argument("tag")
    cli.add_argument("--start", choices=(1, 33), type=int, default=33)
    cli.add_argument("--follow", action="store_true", help="compose compact read continuation")
    cli.add_argument("--dq-pads", action="store_true", help="factor SDRAM enables by pin")
    cli.add_argument("--address-plane", action="store_true",
                     help="parallel SDRAM address decode independent of continuation")
    phase = cli.add_mutually_exclusive_group()
    phase.add_argument("--sample25", dest="phase", action="store_const", const="all",
                       help="test later 25 MHz receive sampling")
    phase.add_argument("--list25", dest="phase", action="store_const", const="shared",
                       help="delay only shared list reads at 25 MHz")
    args = cli.parse_args()
    if args.phase and not args.follow:
        cli.error("phase experiments use the continuation address plane")
    sys.exit(route(args.driver, args.option, args.tag, args.start, args.follow, args.phase,
                   args.dq_pads, args.address_plane))
