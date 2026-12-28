"""Build a timed Image C joint pin bench with the existing sc64_tail generator."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sc64_tail import build as tail, follow, row_study  # noqa: E402
from sc64_joint import capacity, queues  # noqa: E402

original_source = tail.source

# Independent W8 list. These options keep the general recorder and change only
# local memory, MCU decode and (optionally) the PI reservation registers.
RAM_LEDGER = ("stage-decode", "word-decode", "word-window-decode",
              "stage-window-decode", "word-decode-short", "word-stage-decode-short",
              "word-adjacent-decode", "word-bytes-decode",
              "word-pending-decode", "word-pending-decode-short",
              "word-pair-decode", "word-pair-decode-short")
SIGNED_LEDGER = ("stock", "state-pack-decode-short", "state-pack-loss-decode-short",
                 "state-phase-decode-short", *RAM_LEDGER)
ORIGINAL_LEDGER = (*SIGNED_LEDGER, "state-decode", "state-decode-short",
                   "state-window-decode-short", "state-time-decode-short")


def source(file):
    option = os.environ.get("SC64_SPACE", "")
    chain = os.environ.get("SC64_FOLLOW") == "1"
    timed_return = os.environ.get("SC64_RETURN") == "1"
    ledger = os.environ.get("SC64_LEDGER") == "1"
    original_list = ledger and not chain
    if file.name != "tb_chip.sv":
        data = original_source(file)
        if file.name == "n64_cic.sv" and option.startswith("word-pair-"):
            from sc64_joint.word_pair import model
            data += model().encode()
        # The existing parallel decode has a per-cycle Verilator check.
        # Keep the card/list source untouched on this independent path.
        if not chain and os.environ.get("SC64_ADDRESS") and file.name=="memory_sdram.sv":
            data = follow.extend(file.name,data,tail.change,address_plane=True)
        if original_list:
            # Apply the same source edits as the selected PAR and mock build.
            if option and option != "stock":
                data = capacity.modify(file.name,data.decode(),option).encode()
            if os.environ.get("SC64_DQ_PADS"):
                data = capacity.dq_pads(file.name,data,tail.change)
            # CMD17 ring priming generates no stops. With no carried
            # commands, service[stops] is exactly the descriptor ordinal.
            if file.name == "sd_model.sv":
                # Index the card starts across a complete twelve-layer frame.
                card = tail.change(data.decode(), "int service [0:43];", "int service [0:527];")
                return tail.change(card, "bit use_service = 0;",
                    """bit use_service = 0; int paid = 0; initial void'($value$plusargs("RETAIN_PCT=%d", paid));""").encode()
            return data
        if option:
            data = capacity.modify(file.name, data.decode(), option).encode()
        if os.environ.get("SC64_JOINT_VARIANTS") in ("1", "2"):
            data = row_study.instrument(file.name, data, tail.change)
        if os.environ.get("SC64_JOINT_VARIANTS") == "2":
            data = queues.instrument(file.name, data, tail.change)
        if chain:
            data = follow.extend(file.name, data, tail.change, address_plane=True)
        if os.environ.get("SC64_SAMPLE25"):
            data = capacity.sample25(file.name, data, tail.change,
                                     shared=os.environ["SC64_SAMPLE25"] == "shared")
        if os.environ.get("SC64_DQ_PADS"):
            data = capacity.dq_pads(file.name, data, tail.change)
        if timed_return and file.name == "sd_model.sv":
            data = tail.change(data.decode(), "assign dat = doe ? d : 4'hz;",
                               (HERE / "return_model.svh").read_text()).encode()
        return data
    # Preserve all fburst pin assignments, delays, and data checks.
    tb = original_source(file).decode() if chain else file.read_text()
    if option:
        tb = capacity.bench(tb, option)
    start = "    task fburst("
    monitor = (HERE / "joint.svh").read_text()
    if os.environ.get("SC64_FW_READ"):
        for fixture in ("firmware_read.svh", "firmware_join.svh", "firmware_list.svh",
                        "firmware_pair.svh", "firmware_cancel.svh", "firmware_reader.svh"):
            monitor += "\n" + (HERE / fixture).read_text()
    if os.environ.get("SC64_DQ_PADS"):
        monitor += """
always @(negedge clk) if (cyc>100) begin
    if (dut.memory_sdram_inst.sdram_dq_output_enable !== {16{({cs,ras,cas,we}==4'b0100)}})
        $fatal(1,"SDRAM individual enables did not follow registered WRITE");
end
"""
    if os.environ.get("SC64_JOINT_VARIANTS") == "2":
        monitor = tail.change(monitor, "[4:0] j_fill", "[6:0] j_fill")
        monitor = tail.change(monitor, "[4:0] j_available", "[5:0] j_available")
        monitor = tail.change(monitor, "j_fill == 16", "j_fill == (dut.sd_collect_inst.deep ? 64 : 16)")
    replay = os.environ.get("SC64_REPLAY") == "1"
    if replay:
        monitor += "\n" + (HERE / "replay.svh").read_text()
    if ledger:
        monitor += "\n" + (HERE / "frame.svh").read_text()
        ledger_text = (HERE / "ledger.svh").read_text()
        monitor += "\n" + tail.change(ledger_text, "// INSERT_REPAIR_TASKS",
                                       (HERE / "repair.svh").read_text())
    if os.environ.get("SC64_STRIPS"):
        monitor += "\n" + (HERE / "strips.svh").read_text()
    tb = tail.change(tb, start, monitor + "\n" + start)
    check = "if (ad !== want_) nbad++;"
    observer = "rp_sample(i); " if replay else ""
    tb = tail.change(tb, check, "joint_sample(i); " + observer + check)
    branch = '        if ($test$plusargs("SDL")) begin sd_tests();'
    tb = tail.change(tb, branch, '''        if ($test$plusargs("JOINT")) begin
            joint_suite();
            $finish;
        end else ''' + branch.lstrip())
    if os.environ.get("SC64_FW_READ"):
        call = '        if ($test$plusargs("JOINT")) begin'
        tb = tail.change(tb, call, """        if ($test$plusargs("FWREAD")) begin
            fw_suite();
            $finish;
        end else """ + call.lstrip())
    if replay:
        call = '        if ($test$plusargs("JOINT")) begin'
        tb = tail.change(tb, call, """        if ($test$plusargs("RP=")) begin
            replay_suite();
            $finish;
        end else """ + call.lstrip())
    if original_list:
        tb = tail.change(tb, '    task job(input int e,', """    int follow_mode = 0;
    int joins = 0;
    initial void'($value$plusargs("FOLLOW=%d", follow_mode));
    task job(input int e,""")
        tb = tail.change(tb, '!(follow_mode inside {0,4})', 'follow_mode != 0')
        tb = tail.change(tb, ' || dut.sd_list_inst.carried)', ')')
    if chain:
        tb = tail.change(tb, '    if (card.use_service && card.stops != rp_n)',
                         """    $display("RCHAIN,%0d,%0d,%0d,%0d,%0d",card.cmds,card.stops,joins,follow_mode,card.paid);
    if (card.use_service && (card.stops + joins != rp_n || card.cmds != 2*card.stops))""")
        tb = follow.extend(file.name, tb.encode(), tail.change, address_plane=True).decode()
        if timed_return:
            tb = tail.change(tb, "    task share_tests;",
                             (HERE / "return_test.svh").read_text()+"\n    task share_tests;")
            tb = safe_phase(tb)
            tb = tail.change(tb, "    task share_tests;",
                             (HERE / "seam.svh").read_text()+"\n    task share_tests;")
            anchor = "    card.lat = 17508; card.gap = 4; card.ncr = 5; GAPNS = 450;"
            tb = tail.change(tb, anchor, '    if ($test$plusargs("SEAM")) begin seam_suite(); return; end\n'+anchor)
            if os.environ.get("SC64_SAMPLE25"):
                tb = tail.change(tb, "wire sample_now = dut.sd_top_inst.sd_clk_rising;",
                                 "wire sample_now = dut.sd_top_inst.sd_dat_inst.rx_sample;")
            tb = tail.change(tb, 'if ($test$plusargs("RP=")) begin', """if ($test$plusargs("RETURNS")) begin
            return_test();
            $finish;
        end else if ($test$plusargs("RP=")) begin""")
    if ledger:
        if chain:
            tb = tail.change(tb, ".job(dut.sd_list_inst.head)", ".job(rp_rel_head)")
        tb = tail.change(tb, "32'h1FFF_0800 + 16*e;", "32'h1FFF_0800 + 16*((rp_ring_origin+e)&63);")
        tb = tail.change(tb, 'if ($test$plusargs("RP=")) begin', """if ($test$plusargs("LD=")) begin
            ledger_suite();
            $finish;
        end else if ($test$plusargs("RP=")) begin""")
    if os.environ.get("SC64_STRIPS"):
        tb = tail.change(tb, 'if ($test$plusargs("LD=")) begin', """if ($test$plusargs("STRIPS=")) begin
            strip_suite();
            $finish;
        end else if ($test$plusargs("LD=")) begin""")
    return tb.encode()


def safe_phase(tb):
    """Use the real cancellation suite to observe shared, MCU and unshared reads."""
    start = tb.index("task safe_tests;")
    old = tb[start:tb.index("endtask", start)]
    new = tail.change(old, "rset(16, 3);", 'rset(16, $test$plusargs("SAFE25") ? 2 : 3);')
    for n, op in enumerate(("jobs(dest, 3);", "rset(23, 32'h5);", "lrun(dest, 3);")):
        new = tail.change(new, op, 'if ($test$plusargs("SAFE25")) begin '
                          f'sample_record=3*k+{n}; sample_logged=0; end\n        ' + op)
    return tail.change(tb, old, new)


if __name__ == "__main__":
    if sys.argv[1:] == ["--filter"]:
        tail.source = source
        tail.filter_inputs()
    else:
        # Only the filter executable path is redirected. In the child, the
        # sc64_tail module has its normal location and unchanged input filters.
        tail.HERE = HERE
        os.environ["SC64_JOINT_VARIANTS"] = "0"
        os.environ.pop("SC64_SPACE", None)
        os.environ.pop("SC64_REPLAY", None)
        os.environ.pop("SC64_FW_READ", None)
        if "--firmware-read" in sys.argv:
            if any(a in sys.argv for a in ("--variants", "--queues", "--continuation", "--replay",
                                           "--row-study", "--capacity", "--address-plane", "--dq-pads")):
                sys.exit("Firmware read fixture uses unmodified Image C")
            sys.argv.remove("--firmware-read")
            os.environ["SC64_FW_READ"] = "1"
        os.environ.pop("SC64_FOLLOW", None)
        os.environ.pop("SC64_ADDRESS", None)
        if "--address-plane" in sys.argv:
            sys.argv.remove("--address-plane")
            os.environ["SC64_ADDRESS"] = "1"
        os.environ.pop("SC64_DQ_PADS", None)
        if "--dq-pads" in sys.argv:
            sys.argv.remove("--dq-pads")
            os.environ["SC64_DQ_PADS"] = "1"
        os.environ.pop("SC64_SAMPLE25", None)
        for flag, value in (("--sample25", "all"), ("--list25", "shared")):
            if flag in sys.argv:
                if "--follow" not in sys.argv or "SC64_SAMPLE25" in os.environ:
                    sys.exit("Select --follow and only one 25 MHz receive variant")
                sys.argv.remove(flag)
                os.environ["SC64_SAMPLE25"] = value
        os.environ.pop("SC64_RETURN", None)
        if "--return-study" in sys.argv:
            if "--follow" not in sys.argv:
                sys.exit("Return delay study requires --follow")
            sys.argv.remove("--return-study")
            os.environ["SC64_RETURN"] = "1"
        os.environ.pop("SC64_STRIPS", None)
        if "--strips" in sys.argv:
            option = sys.argv[sys.argv.index("--capacity")+1] if "--capacity" in sys.argv else "stock"
            if "--ledger" not in sys.argv or "--follow" in sys.argv or option not in SIGNED_LEDGER:
                sys.exit("Signed strips require the independent eight-word stock, local RAM or packed SD ledger")
            sys.argv.remove("--strips")
            os.environ["SC64_STRIPS"] = "1"
        os.environ.pop("SC64_LEDGER", None)
        if "--ledger" in sys.argv:
            if "--replay" not in sys.argv:
                sys.exit("Ledger requires --replay")
            if "--follow" not in sys.argv:
                option = sys.argv[sys.argv.index("--capacity")+1] if "--capacity" in sys.argv else "stock"
                if option not in ORIGINAL_LEDGER or (
                        option=="stock" and "SC64_DQ_PADS" in os.environ):
                    sys.exit("Original list requires stock, local RAM or the SD-state recorder")
            sys.argv.remove("--ledger")
            os.environ["SC64_LEDGER"] = "1"
        if "--follow" in sys.argv:
            if "--replay" not in sys.argv:
                sys.exit("Joint continuation requires --replay")
            sys.argv.remove("--follow")
            os.environ["SC64_FOLLOW"] = "1"
        if "--replay" in sys.argv:
            if any(a in sys.argv for a in ("--variants", "--queues", "--continuation", "--row-study")):
                sys.exit("Replay uses the original eight-word path")
            sys.argv.remove("--replay")
            os.environ["SC64_REPLAY"] = "1"
        if "--capacity" in sys.argv:
            idx = sys.argv.index("--capacity")
            option = sys.argv[idx + 1]
            if option not in capacity.OPTIONS or any(
                    a in sys.argv for a in ("--variants", "--queues", "--continuation", "--row-study")):
                sys.exit("Select one fixed Image C capacity option: " + ", ".join(capacity.OPTIONS))
            os.environ["SC64_SPACE"] = option
            del sys.argv[idx:idx + 2]
        if "--variants" in sys.argv:
            sys.argv.remove("--variants")
            os.environ["SC64_JOINT_VARIANTS"] = "1"
        if "--queues" in sys.argv:
            sys.argv.remove("--queues")
            os.environ["SC64_JOINT_VARIANTS"] = "2"
        tail.main()
