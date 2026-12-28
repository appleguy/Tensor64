"""Small fabricated log cases for the offline placement and capacity readers."""
import unittest

from . import capacity, pinpaths, sdram_pins
from types import SimpleNamespace
from .frame import backing
from .frame_score import status, timeline
from .time_frame import normalized, compare
from .window_trace_score import PAD, concatenate, quiet
from .space_evidence import hierarchy, paths, placements, saturation_lost


class TestSpace(unittest.TestCase):
    def test_unmarked_handoff_omits_the_frame_arm(self):
        from .pack_trace import command
        unmarked = command("head", "frame", None)
        self.assertNotIn("CAPTURE", unmarked)
        self.assertEqual(command("head", "frame", 0), unmarked + " +CAPTURE=0")
        self.assertEqual(command("head", "frame", 203), unmarked + " +CAPTURE=203")

    def test_first_access_separates_arrival_and_consumption(self):
        from .signed_boundary import first_access
        read = dict(rank=1, prefix=0, offset=111*512, source=111*512, cart=100,
                    size=28416, ack=1332*512, seen=1, need=1, issue=20, launch=21, joined=36)
        a = dict(lba=111,cart=100,slot=63,sectors=107,ack=10,commit=13,idle=12,head=16,visible=18)
        b = dict(lba=218,cart=500,slot=0,sectors=139,ack=23,commit=29,idle=30,head=32,visible=34)
        frame = dict(pi=[read],sd=[a,b])
        item = first_access(frame,1)
        self.assertEqual((item["first_alone"],item["launched_before_next"],item["joined_before_next"]),
                         (1,1,0))
        self.assertEqual(item["commit_lead"],-8)
        with self.assertRaisesRegex(ValueError,"required status"):
            first_access(dict(frame,pi=[dict(read,size=60000)]),1)

    def test_memory_replay_keeps_all_signed_clocks(self):
        from .memory_replay import compare
        log = "FRETURN,10,509,1072,51\nHANDOFF_OK\n- /bench.sv:1: Verilog $finish"
        self.assertEqual(compare(log, log.replace("sv:1", "sv:2")), 2)
        with self.assertRaisesRegex(ValueError, "record 1"):
            compare(log, log.replace(",10,", ",11,"))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(log, log.split("\n- ")[0])

    def test_frozen_residency(self):
        def layer(address, source):
            return SimpleNamespace(descriptors=((4096,2,10,500),),
                fragments=((address,32,0,source,0,0,32,1),))
        a, b = layer(0,20),layer(16,36)
        self.assertEqual(backing([a,b]), ([(4096,1024,5120)],[(0,32,20),(16,32,36)]))
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            backing([a,layer(16,20)])
        with self.assertRaisesRegex(ValueError,"overlaps"):
            backing([a,layer(4090,20)])

    def test_trace_limits_and_alignment(self):
        words=[dict(index=i,kind=kind,ticks=dt,value=v) for i,(kind,dt,v) in enumerate((
            (4,3,0),(4,2,0x6201),(5,1,3),(5,0,0),(4,1,0x6202),(4,2,0x62ff)))]
        close=dict(count=6,mode=75,status=0x840c)
        self.assertEqual(status("extended",close,words)["remaining"],2554)
        bus=[dict(pins=[dict(at=200,value=3),dict(at=230,value=0)])]
        self.assertEqual(timeline(bus,words)[1],30)
        with self.assertRaisesRegex(ValueError,"missed"):
            timeline(bus,words[:2]+words[3:])
        with self.assertRaisesRegex(ValueError,"status|lost"):
            status("extended",dict(close,status=0xc40c),words)
        short=[dict(index=i,kind=4,ticks=5,value=i) for i in range(2048)]
        self.assertEqual(status("ordinary",dict(count=2048,mode=11,status=0xb800),short)["full"],1)
        with self.assertRaises(ValueError):
            status("ordinary",dict(count=2048,mode=11,status=0x9800),short)

    def test_packed_sd_escape_pad_and_short_pair(self):
        from .pack_trace_score import decode
        raw=[0x8000,0,0x6003,0x2000,0xa006,15,0xc000+PAD,0,0x8007,0x62ff]
        def compact(words,flags=0):
            return decode(203,(0x8804+len(words))|flags,words)
        rows,full=compact(raw)
        self.assertFalse(full)
        self.assertEqual([(r["kind"],r["value"],r["width"]) for r in rows],
                         [(4,0,2),(5,3,1),(5,1,1),(5,15,2),(0,0,1),(5,0,1),(4,0x62ff,2)])
        self.assertEqual(rows[-1]["at"],PAD+16)
        self.assertTrue(compact([0]*4091,0x2000)[1])
        self.assertTrue(compact([0]*4090+[0x8000,0xffff],0x2000)[1])
        for words in (raw[:-1],[0xc000+PAD-1],[0xe000],[0xa000,3],[0xa000,16],[0]*4093):
            with self.assertRaises(ValueError):
                compact(words)
        for wrong in (0x8802,0x8804,0xc806,0xa806):
            with self.assertRaises(ValueError):
                decode(203,wrong,[0x8000,0])
        with self.assertRaises(ValueError):
            decode(11,0x8801,[0x4000])

    def test_packed_edge_with_same_tick(self):
        from .pack_trace_score import decode,reconcile,compare
        head=dict(start=dict(origin=1000),
                  pins=[dict(tick=20,value=2),dict(tick=28,value=0)])
        def parse(words):
            return decode(203,0x8804+len(words),words)[0]
        raw=[0x8000,0,0x4001,0,0x8003,0x62ff]
        rows=parse(raw)
        self.assertEqual(reconcile(head,[],rows,True)["skew"],8)
        old=decode(11,0x8804,[0x8000,0,0xa001,2])[0]
        self.assertEqual(compare(dict(decoded=old),dict(decoded=rows))["prefix"],2)
        for invalid in (raw[:-2],raw[:3]+[0x0003]+raw[4:],raw[:3]+[0x2000]+raw[4:],
                        raw[:2]+raw[-2:]+raw[2:-2]):
            with self.assertRaises(ValueError):
                reconcile(head,[],parse(invalid),True)

    def test_sd_marker_window_requires_observed_contiguous_losses(self):
        from .sd_marker_timing import aperture,score
        trials=[dict(kind=1,lead=p,width=w,stall=s,last=z,missing=int(p+w<=4+s//2))
                for p in range(8) for w in range(1,9) for s in (0,4) for z in (1,2)]
        window=aperture(trials)
        rows=[dict(dat=100+d,dma=100,separation=d,layer=0,slot=1,sectors=74,ordinal=i,after_idle=1)
              for i,d in enumerate((0,1,4,5,6,7))]
        m=score(rows,window)["metrics"]
        self.assertEqual((m["free"],m["blocked"],m["tie"],m["free_offsets"]),(2,4,1,5))
        trials[0]["missing"]=0
        with self.assertRaisesRegex(ValueError,"contiguous"):
            aperture(trials)

    def test_marker_requires_exclusive_pi_interval(self):
        from .sd_marker_bus import active,summarize
        row=dict(slot=1,ordinal=0,sectors=74,level=2,width=1,free=4,blocked=6)
        x=dict(slot=1,sectors=74,rx=66,ack=97,commit=123,head=335,visible=460)
        busy=dict(first=75,end=101,index=3,size=32)
        b=dict(pi=[busy],sd=[x],pins=[dict(tick=99,value=2),dict(tick=100,value=0)])
        observed=active(row,b)
        self.assertEqual((observed["start"],observed["span"],observed["occupied"]),(94,2,1))
        busy["first"]=94
        uncertain=active(row,b)
        self.assertEqual(summarize([observed,uncertain])["exposed_without_stall"],1)
        with self.assertRaisesRegex(ValueError,"unmatched"):
            active(dict(row,width=2),b)

    def test_diagnostic_widths_and_arm(self):
        from .pack_trace_score import decode
        # Short delta type 7 uses bit 12 as the event. Long deltas use a
        # normal two-word escape with a reserved value of 16 or 17.
        stream=[0x8000,0x47ff,0xefff,0xf000,0xb000,16,0xbfff,17]
        for mode,base in ((233,0x8808),(235,0x8806)):
            r,full=decode(mode,base+len(stream),stream)
            self.assertFalse(full)
            self.assertEqual([(w["kind"],w["value"],w["ticks"]) for w in r],
                             [(4,0x47ff,0),(7,0,4095),(7,1,0),(7,0,4096),(7,1,8191)])
            for bad in ([0xb000],[0xafff,16],[0xb000,18]):
                with self.assertRaises(ValueError):
                    decode(mode,base+len(bad),bad)
            with self.assertRaises(ValueError):
                decode(mode,0x8804+len(stream),stream)
        with self.assertRaises(ValueError):
            decode(203,0x8805,[0xe000])

    def test_first_byte_decomposition(self):
        from .phase_trace_score import phases
        # A fabricated 2-sector CMD18, first RX at 104. Two further SD
        # clocks after token. The mandatory transfer and one 5-clock gap
        # put DAT release at 4276. Equal busy falls give one combined edge.
        pins=[dict(tick=t,value=v) for t,v in ((3,2),(8,3),(4276,0))]
        job=dict(rx_first=104,rx=4242,ack=4274,commit=4282,head=4500,
                 visible=4700,sectors=2,price=1,n=0,slot=63)
        data=dict(start=dict(origin=0),sd=[job],pins=pins)
        rows=[dict(at=at,kind=k,value=v,width=1) for at,k,v in
              ((3,5,2),(8,5,3),(104,7,0),(4276,5,0),(4500,7,1))]
        result,summary=phases([(0,data)],rows,233,4)
        self.assertEqual(summary["span"],0)
        self.assertEqual([(x["before"],x["inside"],x["tail"]) for x in result],[(97,10,224)])
        with self.assertRaisesRegex(ValueError,"wait"):
            phases([(0,data)],rows,233,6)
        with self.assertRaisesRegex(ValueError,"extra"):
            phases([(0,data)],rows+[rows[-1]],233,4)
        with self.assertRaisesRegex(ValueError,"retirement"):
            phases([(0,data)],rows[:-1],233,4)

    def test_independent_phase_readback(self):
        from .sd_phase_reader import direct
        raw=[0x8000,0,0x4003,0x6005,0xe060,0x104c,0xf0e0,0x8001,0x62ff]
        case=dict(mode=233,initial_status=0x880a,status=0x8808+len(raw),raw=raw,
                  sectors=[2],markers=[0,0x62ff])
        x,=direct(case)["jobs"]
        self.assertEqual((x["dat_rise"],x["dma_rise"],x["rx_first"],x["dat_fall"],x["head"]),
                         (3,8,104,4276,4500))
        self.assertEqual((x["before"],x["inside"],x["tail"]),(97,10,224))
        for bad in (dict(initial_status=0x8808),dict(mode=203),dict(status=0xc811),
                    dict(status=0x8810),dict(markers=[0,1]),dict(sectors=[3]),
                    dict(sectors=[2,2]),dict(sectors=[True]),dict(sectors=[]),
                    dict(raw=raw[:-1],status=0x8810),dict(raw=raw[:2]+[0xa001,6]+raw[3:],status=0x8812),
                    dict(raw=raw[:4]+[0xf060]+raw[5:]),
                    dict(raw=raw+[0xdfff]*(0x1800-0x808-len(raw)),status=0xb800)):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                direct(dict(case,**bad))

    def test_extended_delta_keeps_full_markers(self):
        raw=[dict(index=i,kind=kind,ticks=t,value=value) for i,(kind,t,value) in enumerate(
            ((4,9,0xffff),(3,8176,16),(7,10,16),(0,2,15),(1,50,0)))]
        code=dict(count=5,status=0x880c,mode=139)
        data=normalized(code,raw)
        self.assertEqual([(x["kind"],x["ticks"],x["value"]) for x in data],
                         [(4,9,65535),(0,32752,0),(4,24586,16),(5,2,15),(5,8242,0)])
        self.assertEqual(compare(data,data)["exact"],4)
        with self.assertRaisesRegex(ValueError,"arm"):
            normalized(dict(code,status=0x880a),raw)
        raw[1]["ticks"]=0
        with self.assertRaisesRegex(ValueError,"pad"):
            normalized(code,raw)
        with self.assertRaisesRegex(ValueError,"drift"):
            compare(data,[dict(data[0],ticks=12),*data[1:]])

    def test_opt_in_origin_only(self):
        original = capacity.edits("state-decode-short")
        option = capacity.edits("state-window-decode-short")
        changes = option["n64/n64_profiler.sv"]
        old, new = changes.pop()
        self.assertEqual(option, original)
        self.assertIn("13'h0800",old)
        self.assertIn("(wdata[7:0] == 8'h4B) ? 13'h0400 : 13'h0800",new)

    def test_capture_gap(self):
        self.assertEqual(quiet(0)["pads"], 0)
        self.assertEqual(quiet(PAD*15-1)["pads"], 0)
        self.assertEqual(quiet(PAD*15), dict(count=PAD*15, low=0, pads=1, high=1))
        self.assertEqual(quiet(PAD*15+16)["low"], 1)
        with self.assertRaises(ValueError):
            quiet(-1)

    def test_capture_joins(self):
        span = PAD*15
        rows = [dict(open=span, close=span+15, events=7, states=4, slow_ticks=1),
                dict(open=span*2+32, close=span*2+47, events=7, states=4, slow_ticks=1)]
        result = concatenate(rows, 4*span+47)["totals"]
        self.assertEqual([r["cumulative"] for r in rows], [7,14])
        self.assertEqual(result["active"], 13)
        self.assertEqual(result["window_pads"], 14)
        self.assertEqual(result["step_pads"], 18)
        self.assertEqual(result["step_bound"], 18)
        self.assertEqual(result["first_full_2048"], -1)
        with self.assertRaises(ValueError):
            concatenate(rows[::-1],4*span+47)

    def test_full_status_independent_of_event_loss(self):
        check = "PASS trace stops when full, status "
        for size, code in ((12, "800"), (14, "c00")):
            self.assertEqual(saturation_lost(check+"b"+code, size), 0)
            self.assertEqual(saturation_lost(check+"f"+code, size), 1)
            for wrong in ("9"+code, "3"+code, "b801", "fc00" if size==12 else "f800"):
                with self.assertRaises(ValueError):
                    saturation_lost(check+wrong, size)

    def test_state_trace_preserves_writer_and_disarm(self):
        for suffix in ("", "-short"):
            changes = capacity.edits("state-decode"+suffix)
            self.assertNotIn("n64/n64_top.sv", changes)
            self.assertEqual("memory/memory_bram.sv" in changes, bool(suffix))
            trace = changes["n64/n64_profiler.sv"]
            self.assertEqual(("13'h1C00", "13'h1800") in trace, bool(suffix))
            applied = "\n".join(new for old, new in trace)
            self.assertIn("wire pi_event = 1'b0;", applied)
            self.assertIn("sd_on <= wdata[3];", applied)
            self.assertIn("lost <= wdata[0] && (wdata[4] || wdata[2]);", applied)

    def test_full_buffer_memory_experiments_are_isolated(self):
        control=capacity.edits("decode")
        staging=capacity.edits("stage-decode")
        words=capacity.edits("word-decode")
        spi="mcu/mcu_top.sv"
        self.assertEqual(set(staging),{spi})
        self.assertEqual(staging[spi][:len(control[spi])],control[spi])
        self.assertEqual(set(words),{spi,"n64/n64_cic.sv"})
        self.assertEqual(words[spi],control[spi])
        self.assertTrue(all("readmemh" not in a+b for a,b in words["n64/n64_cic.sv"]))
        for option in ("word-decode","stage-decode"):
            self.assertEqual(capacity.modify("memory_bram.sv","same",option),"same")
            self.assertEqual(capacity.modify("n64_profiler.sv","same",option),"same")

    def test_store_reset_counts_only_each_legal_mask_and_edge(self):
        from .word_reset import score
        text = "".join(f"RESET,{phase},{mask},{int(phase>0)},0,{int(phase>0)}\n"
                       for phase in range(3) for mask in (15, 3, 12, 1, 2, 4, 8))
        text += "RESTART,1000,42\nRESET_OK\n"
        self.assertEqual(score(text)["metrics"]["at_request_committed"], 0)
        self.assertEqual(score(text)["metrics"]["at_ack_committed"], 7)
        with self.assertRaisesRegex(ValueError, "masks"):
            score(text.replace("0,15,", "0,12,"))
        with self.assertRaisesRegex(ValueError, "lost data"):
            score(text.replace("1,15,1,0,1", "1,15,1,0,0"))

    def test_ram_output_pin_names_and_alias_consistency(self):
        from .word_init import output_pins
        for name in ("ram_o", "ram_output"):
            net = f'(net (rename {name}_24 "{name}[24]") (joined\n (portRef DO15 (instanceRef ram_ram_0_1)))'
            self.assertEqual(output_pins(net), [(24, 1, 15)])
            self.assertEqual(output_pins(net.replace("[24]", "[25]")), [])
            self.assertEqual(output_pins(net.replace("DO15", "DI15")), [])

    def test_byte_array_geometry_and_pin_order(self):
        from .word_init import BYTES, geometry, output_pins
        rows = [f"-Contains EBR {name}:  TYPE= PDPW8KC,  Width= 8,  Depth_R= 512,"
                for name in BYTES]
        self.assertEqual(geometry("\n".join(rows)), (BYTES, dict.fromkeys(range(4), 8)))
        with self.assertRaisesRegex(ValueError, "geometry"):
            geometry("\n".join(rows[:-1]))
        net = '(net (rename ram_output_31 "ram_output[31]") (joined\n (portRef DO16 (instanceRef ram_3_ram_3_0_0)))'
        self.assertEqual(output_pins(net, BYTES), [(31, 3, 16)])

    def test_hold_cell_counter_ignores_routes_and_other_memory(self):
        from .word_init import output_registers
        self.assertEqual(output_registers("""
          (instance ram_output_ret_63 (viewRef PRIM (cellRef FD1S3AX (libraryRef LUCENT)))
          (instance (rename ram_output_ret_0 "ram_output_ret[0]") (viewRef PRIM (cellRef FD1P3AX (libraryRef LUCENT)))
          (instance ram_output_ret_1 (viewRef PRIM (cellRef ORCALUT4 (libraryRef LUCENT)))
          (instance ram_output_2 (viewRef PRIM (cellRef FD1S3AX (libraryRef LUCENT)))
          (portRef Q (instanceRef ram_output_ret_0))
        """), 2)

    def test_separate_read_changes_only_the_unused_read_port(self):
        cpu = "n64/n64_cic.sv"
        source = "\n".join(a for a, _ in capacity.edits("word-decode")[cpu])
        plan = capacity.edits("word-adjacent-decode")
        self.assertEqual(plan["mcu/mcu_top.sv"], capacity.edits("decode")["mcu/mcu_top.sv"])
        rtl = capacity.modify("n64_cic.sv", source, "word-adjacent-decode")
        self.assertIn("ram_addr ^ {8'd0, ram_store}", rtl)
        self.assertIn("ram_output <= ram[ram_read_index]", rtl)
        self.assertIn("if (ram_store) ram[dbus_addr[10:2]] <= ram_merged", rtl)
        self.assertNotIn("if (!ram_store)", rtl)

    def test_pending_write_is_independent_of_reset_and_buffer_size(self):
        cpu = "n64/n64_cic.sv"
        full = capacity.edits("word-pending-decode")
        short = capacity.edits("word-pending-decode-short")
        self.assertEqual(short, {**capacity.edits("decode-short"), cpu:full[cpu]})
        text = full[cpu][0][1]
        self.assertIn("ram[store_index] <= ram_merged", text)
        self.assertIn("ibus_cycle && !ibus_ack && !ram_store", text)
        self.assertIn("dbus_cycle && !dbus_ack && dbus_write", text)

    def test_separate_byte_writes_keep_the_request_edge(self):
        cpu = "n64/n64_cic.sv"
        source = "\n".join(a for a, _ in capacity.edits("word-decode")[cpu])
        rtl = capacity.modify("n64_cic.sv", source, "word-bytes-decode")
        self.assertEqual(rtl.count("if (dbus_wmask["), 4)
        self.assertEqual(rtl.count("ram[dbus_addr[10:2]]"), 4)
        self.assertNotIn("dbus_ack", rtl)
        self.assertIn("ram[ram_read_index]", rtl)

    def test_pair_edges_and_enabled_lanes(self):
        from . import word_pair
        cpu = "n64/n64_cic.sv"
        options = capacity.edits("word-pair-decode")
        short = capacity.edits("word-pair-decode-short")
        self.assertEqual(short, {**capacity.edits("decode-short"), cpu: options[cpu]})
        text = "\n".join(value for _, value in options[cpu])
        self.assertEqual(text.count("PDPW8KC #"), 2)
        for i in range(4):
            self.assertIn(f".BE{i%2}(dbus_wmask[{i}])", text)
            for j in range(8):
                lane = 9*(i%2)+j
                self.assertIn(f".DI{lane}(dbus_wdata[{8*i+j}])", text)
                self.assertIn(f".DO{(lane+9)%18}(ram_output[{8*i+j}])", text)
        self.assertNotIn("dbus_ack", text)
        self.assertIn("assign {DO17", word_pair.model())

    def test_pair_init_uses_two_nine_bit_lanes(self):
        from .word_pair import init_fields
        words = [0x67452301] + [0]*14 + [0xffffffff, 0xaabbccdd] + [0]*494 + [0xfedcba98]
        lo = init_fields(words, 0)
        hi = init_fields(words, 1)
        self.assertEqual(len(words), 512)
        self.assertEqual(lo.count("INITVAL_"), 32)
        self.assertIn('INITVAL_00("0x1FEFF' + '0'*70 + '04601")', lo)
        self.assertIn('0CE45")', hi)
        self.assertIn('198DD")', lo)
        self.assertIn('INITVAL_1F("0x1FCDC' + '0'*75 + '")', hi)
        with self.assertRaisesRegex(ValueError, "unsigned"):
            init_fields(words + [0], 0)

    def test_direct_memory_matches_records_after_control_warning_only(self):
        from .memory_replay import compare
        message = "%Warning: ../../../sw/cic/build/cic.mem:0: $readmem file not found\n"
        events = "PASS FPGA id 64\nHEAD,10,1\nHANDOFF_OK\n- /a.sv:1: Verilog $finish"
        self.assertEqual(compare(message + events, events, True), 3)
        for bad in (events, "more\n"+message+events, 2*message+events, message+events.replace("10", "11")):
            with self.assertRaises(ValueError):
                compare(bad, events, True)
        with self.assertRaises(ValueError):
            compare(message+events, events)

    def test_explicit_byte_pair_netlist(self):
        from .word_init import PAIR, geometry, pair_inputs
        rows = [f"-Contains EBR {name}:  TYPE= PDPW8KC,  Width= 16,  Depth_R= 512," for name in PAIR]
        self.assertEqual(geometry("\n".join(rows)), (PAIR, {0:16, 1:16}))
        ports = []
        for bank, name in enumerate(PAIR):
            def connect(pin, net):
                ports.append(f'(net (rename n "{net}") (joined\n  (portRef {pin} (instanceRef {name}))\n))')
            connect("CEW", "ram_store")
            for lane in (0, 1):
                index = 2*bank + lane
                connect(f"BE{lane}", f"dbus_wmask[{index}]")
                for j in range(8):
                    connect(f"DI{9*lane+j}", f"dbus_wdata[{8*index+j}]")
            for j in range(9):
                connect(f"ADW{j}", f"dbus_addr[{j+2}]")
                connect(f"ADR{4+j}", "ram_read_index[0]" if not j else f"ram_addr[{j}]")
        edi = "\n".join(ports)
        self.assertEqual(pair_inputs(edi), 74)
        for port in ("dbus_wmask[2]", "dbus_addr[10]", "ram_read_index[0]", "dbus_wdata[7]"):
            with self.assertRaisesRegex(ValueError, "unexpected port"):
                pair_inputs(edi.replace(port, "missing"))

    def test_short_ram_composition_preserves_addressing(self):
        short=capacity.edits("decode-short")
        one=capacity.edits("word-decode-short")
        both=capacity.edits("word-stage-decode-short")
        cpu="n64/n64_cic.sv"
        self.assertEqual(one,{**short,cpu:capacity.edits("word-decode")[cpu]})
        self.assertEqual(both,{**one,**capacity.edits("stage-decode")})
        self.assertEqual(capacity.edits("stage-window-decode")["n64/n64_pi.sv"],
                         capacity.edits("word-window-decode")["n64/n64_pi.sv"])

    def test_quiet_predecode_preserves_control_edits(self):
        for suffix in ("", "-short"):
            changes = capacity.edits("quiet-decode"+suffix)
            expected = {**capacity.edits("quiet"+suffix), **capacity.edits("decode")}
            self.assertEqual(changes, expected)
            self.assertNotIn("n64/n64_profiler.sv", changes)
            self.assertEqual("memory/memory_bram.sv" in changes, bool(suffix))

    def test_skip_is_not_a_failure_or_completion(self):
        p = placements("""5_3 * 0 0.012 0 0.1 0 0:05 Completed
5_8 0 -0.030 3 0.1 0 15 Completed
5_9 - - - - - 29 Skipped""")
        self.assertEqual(p[0]["setup_ns"], 0.012)
        self.assertTrue(p[0]["selected"])
        self.assertFalse(p[1]["selected"])
        self.assertEqual(p[2], {"name": "5_9", "skipped": True})
        with self.assertRaises(ValueError):
            placements("5_3 0 0.012 0 0.1 0 01:20 Completed")

    def test_maxdelay_counted_once(self):
        pattern = ('Preference: MAXDELAY FROM PORT "n64_pi_read" TO PORT '
                   '"n64_pi_ad[3]" 15.000000 ns ;\n'
                   'Passed: The following path meets requirements by {}ns\n')
        self.assertEqual(paths(pattern.format(4.2) + pattern.format(2.1)),
                         {"n64_pi_read": {"n64_pi_ad[3]": 10.8}})

    def test_hierarchy_keeps_fractional_shares(self):
        sample = """Report for cell foo
   Instance path: top/foo
       SLIC 16.25 5.0
       EBR 3 8.1
SUB MODULES
       SLIC 2 1.0"""
        self.assertEqual(hierarchy(sample)["top/foo"], {"SLIC": 16.25, "EBR": 3})

    def test_phase_option_only_moves_rx(self):
        def exact(body, old, new):
            self.assertEqual(body.count(old), 1)
            return body.replace(old, new)
        labels = ["RX_WAIT", "RX", "TX_STATUS_WAIT", "TX_STATUS", "RX_WAIT", "RX"]
        text = "    // DAT state\n" + "".join(
            f"    STATE_{key}: begin\n        if (sd_clk_rising) begin\n            step={i};\n"
            for i, key in enumerate(labels))
        result = capacity.sample25("sd_dat.sv", text.encode(), exact).decode()
        self.assertEqual(result.count("if (rx_sample)"), 4)
        self.assertEqual(result.count("if (sd_clk_rising)"), 2)
        self.assertIn("clock_mode == 2'd2", result)
        gate = capacity.sample25("sd_dat.sv", text.encode(), exact, shared=True).decode()
        self.assertIn("shared_late <= sd_scb.list_rx && (sd_scb.clock_mode == 2'd2)", gate)
        self.assertIn("else if (sd_scb.dat_start_read)", gate)
        self.assertIn("wire rx_sample = shared_late ?", gate)
        self.assertNotIn("list_rx", result)
        scb = b"interface sd_scb ();\n    modport dat (\n    );"
        self.assertIn(b"input clock_mode, list_rx,",
                      capacity.sample25("sd_scb.sv", scb, exact, shared=True))
        top = b"wire share, collect_pending, burst_request, burst_ok, burst_take;"
        self.assertIn(b"assign sd_scb.list_rx = share;",
                      capacity.sample25("top.sv", top, exact, shared=True))
        self.assertEqual(capacity.sample25("top.sv", top, exact), top)
        self.assertEqual(capacity.sample25("sd_cmd.sv", b"unaltered", exact), b"unaltered")
        with self.assertRaises(ValueError):
            capacity.sample25("sd_dat.sv", text.replace("STATE_RX:", "STATE_X:").encode(), exact)

    def test_dq_driver_keeps_register_and_polarity(self):
        def exact(body, old, new):
            self.assertEqual(body.count(old), 1)
            return body.replace(old, new)
        text = b"""logic sdram_dq_output_enable;
        sdram_dq_output_enable <= 1'b0;
        sdram_dq_output_enable <= (sdram_next_cmd == CMD_WRITE);
        assign sdram_dq = sdram_dq_output_enable ? sdram_dq_output : 16'hZZZZ;"""
        result = capacity.dq_pads("memory_sdram.sv", text, exact)
        self.assertIn(b"enable <= 16'd0", result)
        self.assertIn(b"enable <= {16{(sdram_next_cmd == CMD_WRITE)}}", result)
        self.assertIn(b"enable[pad] ? sdram_dq_output[pad] : 1'bZ", result)
        self.assertEqual(capacity.dq_pads("sd_dat.sv", text, exact), text)

    def test_sdram_uses_terminal_route_and_ignores_clock_fanout(self):
        source = """   Source:    FF       Q          m/oe    (from clk +)
   Destination:   Port   Pad   sdram_dq[0]
   Data Path Delay:  6.501ns
   Clock Path Delay: 1.222ns
   Clock path pll to SLICE_5:
ROUTE  999  1.222  pll to X clk
       --------
   Data path SLICE_5 to sdram_dq[0]:
REG_DEL  ---  0.500 R to Q
ROUTE 16  2.001 Q to T oe
TDTS_DEL --- 4.000 T to PAD sdram_dq[0]
        --------"""
        row = sdram_pins.endpoint(source, "output", -0.101)
        self.assertEqual((row["function"], row["fanout"], row["route_ns"]), ("enable", 16, 2.001))
        self.assertEqual((row["slack_ns"], row["dest"]), (-0.101, "sdram_dq[0]"))
        with self.assertRaises(ValueError):
            sdram_pins.endpoint(source.replace("TDTS_DEL", "DQX_DEL"), "output", 1)
        with self.assertRaises(ValueError):
            sdram_pins.groups(source)

    def test_enable_is_not_output_data(self):
        sample = """  CLOCK_TO_OUT PORT "sd_dat[0]" CLKNET "clk"
Report:    6.000ns delay U to sd_dat[0]

   Name Fanout Delay
REG_DEL --- 1.000 X
ROUTE 4 2.000 from to PADDT inst/sd_dat_oe
TDTS_DEL --- 3.000 to sd_dat[0]
        --------
  CLOCK_TO_OUT PORT "sd_dat[0]" CLKNET "clk"
Report:    3.000ns delay V to sd_dat[0]

   Name Fanout Delay
C2OUT_DEL --- 0.400 X
ROUTE 1 0.200 from to IOLDO sd_dat_out0
OP0PAD_DEL --- 2.400 to sd_dat[0]
        --------"""
        a, b = pinpaths.parse(sample)
        self.assertEqual((a["function"], a["launch"], a["route_ns"]), ("enable", "sd_dat_oe", 2.0))
        self.assertEqual((b["function"], b["launch"], b["route_ns"]), ("data", "sd_dat_out0", 0.2))
        with self.assertRaises(ValueError):
            pinpaths.parse(sample.replace("TDTS_DEL", "MYSTERY_DEL"))

    def test_short_recorder_and_address_holes(self):
        edits = capacity.edits("decode-short")
        text = "\r\n".join(a.replace("\n", "\r\n") for a, _ in edits["mcu/mcu_top.sv"])
        result = capacity.modify("mcu_top.sv", text, "decode-short")
        self.assertEqual(result.count("read_select[REG_"), 33)
        self.assertNotIn("read_select[REG_SAVE_COUNT]", result)
        self.assertIn("parallel_case", result)
        self.assertIn("n64/n64_profiler.sv", edits)
        self.assertNotIn("n64/n64_profiler.sv", capacity.edits("quiet-short"))
        self.assertEqual(capacity.edits("stock"), {})
        with self.assertRaises(ValueError):
            capacity.modify("mcu_top.sv", text + text, "decode-short")
