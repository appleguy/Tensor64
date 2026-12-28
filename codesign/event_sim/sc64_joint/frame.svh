// One unbroken list and one recording over a sequence of guest layers.
// The guest pays for markers. No activity on the memory model between
// layers other than the actual controller and the PI master.
bit frame_mode;
// +HANDOFF passes the live ring from the signed first readout to decode.
// Only the host-side file and stopwatch cross here. The DUT stays running.
int handoff_file=0, handoff_phase=0, handoff_tail, handoff_mode=-1;
int frame_layers, frame_index, frame_quiet, frame_after, frame_tail;
int frame_first, frame_jobs=0;
logic [3:0] frame_sd;
wire [3:0] frame_status = dut.n64_top_inst.sd_trace;

always @(negedge clk) if (frame_mode) begin
    if (rp_live && frame_status != frame_sd)
        $display("FPIN,%0d,%0d,%0d", cyc-rp_origin,frame_sd,frame_status);
    frame_sd=frame_status;
end

task automatic frame_load(input int f);
    int cold,hot,addr,bytes,source;
    if ($fscanf(f,"%d %d %d %d",frame_layers,cold,hot,frame_after)!=4 ||
        frame_layers<1 || frame_layers>12 || cold<1 || cold>528 || hot<1 || hot>12000 ||
        frame_after<0 || frame_after>100000000)
        $fatal(1,"bad frame header");
    // Seed all resident regions once and poison future write ranges.
    for (int j=0;j<cold+hot;j++) begin
        if ($fscanf(f,"%d %d %d",addr,bytes,source)!=3 || addr<0 || bytes<=0 ||
            addr+bytes>'h4000000 || addr%2 || bytes%2 || source<0 || source%2)
            $fatal(1,"invalid initial memory region");
        for (int k=0;k<bytes;k+=2)
            ram.mem[(addr+k)/2] = j<cold ? ~rp_pattern(source+k) : rp_pattern(source+k);
    end
endtask

task automatic frame_reset;
    // Only the scoreboard uses per-layer indices. Nothing resets in the DUT.
    rp_seen=0; rp_polls=0; rp_last_hw=0;
    rp_tx=0; rp_byte=0; rp_ac_job=0; rp_ac_byte=0; rp_rx_job=0; rp_rx_byte=0;
    rp_early=0; rp_badaddr=0; rp_visits=0; rp_streak=0; rp_under=0; rp_badgroup=0;
    rp_oe=0; rp_underflow=0; rp_wrong=0; rp_first_bad=-1; rp_dq_bad=0;
    rp_block=0; rp_full=0; rp_refresh=0; rp_read=0; rp_stopped=0;
    ld_reads=0; ld_catchup=0; ld_posted=0; ld_sent=0;
    for (int r=0;r<5;r++) ld_ack[r]=0;
endtask

task automatic frame_arm(input int mode);
    logic [15:0] st;
    // Protect one halfword below the opt-in range and test its start.
    pwr(32'h1ffe_07fe, 16'ha197);
    pwr(32'h1ffe_0800, 16'h3553);
    pw32(32'h1fff_001c, 32'h5400_0000 | (mode<<16));
    prd(32'h1fff_001c, st);
    if (st !== ((mode==75) ? 16'h8402 : mode==139 ? 16'h8804 : mode==203 ? 16'h8806 :
                mode==235 ? 16'h8808 : mode==233 ? 16'h880a : mode ? 16'h8802 : 16'h0800))
        $fatal(1,"unsupported frame arm %h",st);
    frame_first=cyc;
endtask

task automatic frame_read(input int mode);
    logic [15:0] st, code, value;
    int base, count;
    if (frame_after>0) #(10*frame_after);
    pwr(32'h1fff_001e, 16'h62ff);
    frame_tail=cyc;
    #1000;
    prd(32'h1fff_001c, st);
    pwr(32'h1fff_001c, 16'h5400);
    base=mode==75 ? 'h400 : mode==139 ? 'h802 : 'h800;
    count=(int'(st[12:0])-base)/2;
    if (st[15]!=(mode!=0) || st[14] || st[0] || count<0 || count>2560 ||
        (mode==0 && st!==16'h0800))
        $fatal(1,"invalid frame status %h",st);
    $display("FCLOSE,%0d,%0d,%0d,%0d,%0d,%0d,%0d", mode,st,frame_first,frame_tail,
             card.cmds,card.stops,count);
    for (int i=0;i<count;i++) begin
        prd(32'h1ffe_0000 + base*2 + i*4, code);
        prd(32'h1ffe_0002 + base*2 + i*4, value);
        $display("TRWORD,%0d,%0d,%0d,%0d",i,code[15:13],code[12:0],value);
    end
    prd(32'h1ffe_07fe, value);
    if (value!==16'ha197) $fatal(1,"lower guard overwritten");
    prd(32'h1ffe_0800, value);
    if (mode!=75 && value!==16'h3553) $fatal(1,"legacy address changed");
    prd(32'h1fff_001c, st);
    if (st!==16'h0800 || ram.viol || fails || card.stops!=frame_jobs ||
        card.cmds!=2*frame_jobs) $fatal(1,"frame did not close cleanly");
endtask

// Read every stored halfword through the unmodified PI buffer port.
// No record-width assumption. Host decoding uses the negotiated mode.
task automatic handoff_read;
    logic [15:0] st,v;
    int base,words;
    pwr(32'h1fff_001e,16'h62ff);
    frame_tail=cyc;
    #1000;
    prd(32'h1fff_001c,st);
    pwr(32'h1fff_001c,16'h5400);
    base=handoff_mode==235 ? 'h806 : handoff_mode==233 ? 'h808 :
         handoff_mode==203 ? 'h804 : 'h800;
    words=int'(st[12:0])-base;
    if (st[15]!=(handoff_mode!=0) || st[14] || words<0 ||
        (handoff_mode==0 && st!==16'h0800) || base+words>'h1c00)
        $fatal(1,"invalid handoff trace status %h",st);
    $display("PCLOSE,%0d,%0d,%0d,%0d,%0d,%0d",handoff_mode,st,frame_first,frame_tail,base,words);
    for (int i=0;i<words;i++) begin
        prd(32'h1ffe_0000+2*(base+i),v);
        $display("PHALF,%0d,%0d",i,v);
    end
    prd(32'h1ffe_07fe,v);
    if (v!==16'ha197) $fatal(1,"trace lower guard overwritten");
    prd(32'h1ffe_0800,v);
    if (v!==16'h3553) $fatal(1,"trace lease crossed");
    prd(32'h1fff_001c,st);
    if (st!==16'h0800 || ram.viol || fails || card.stops!=frame_jobs ||
        card.cmds!=handoff_phase+2*frame_jobs)
        $fatal(1,"bad handoff readback");
endtask
