// A delayed ordinary SC64 reply. Use N64 register accesses and MCU SPI,
// with a synthetic card and no change to the Image C DUT. Delay is an
// assumed compute window on the guest side, in 100 MHz ticks since issue.
localparam logic [31:0] FJ_SCR = 32'h1fff0000, FJ_DEST = 32'h12000000;

task automatic fj_issue(input int cmd, input int a, input int b);
    pw32(FJ_SCR+4,a);
    pw32(FJ_SCR+8,b);
    pw32(FJ_SCR,cmd);
endtask

task automatic fj_check_request(input int cmd, input int a, input int b);
    logic [31:0] value;
    rget(9,value);
    if (value[8:0] !== (cmd|256)) $fatal(1,"wrong pending command %x",value);
    rget(7,value);
    if (value !== a) $fatal(1,"request arg 0 changed %x",value);
    rget(8,value);
    if (value !== b) $fatal(1,"request arg 1 changed %x",value);
endtask

task automatic fj_reply(input int a, input int b, input bit fault);
    rset(7,a);
    rset(8,b);
    rset(9,fault ? 32'h600 : 32'h200);
endtask

task automatic fj_scr(input byte cmd, input bit busy, input bit fault);
    logic [31:0] value;
    prd32(FJ_SCR,value);
    if (value[31:30] !== {busy,fault} || value[7:0] !== cmd)
        $fatal(1,"CFG observation %x expected %x busy %b err %b",value,cmd,busy,fault);
endtask

task automatic fj_interrupt(input bit use_nmi);
    if (use_nmi) begin
        n64_nmi=0; #2000; n64_nmi=1;
    end else begin
        n64_reset=0; #2000; n64_reset=1;
    end
    #2000;
    if (dut.n64_scb.cfg_unlock) $fatal(1,"configuration did not relock");
endtask

task automatic fj_one(input int id, input int lba, input int count, input int delay_ticks,
                      input int scenario, input bit fault);
    int started,stopped,completed,checked,readback,reply_a,reply_b;
    bit interrupted,mid,ok_to_read;
    logic [31:0] value;
    interrupted=scenario>=2;
    mid=(scenario==2 || scenario==3);
    // Explicitly select the next LBA, including after faults. Verify both
    // sides of the request. The model stands in for cfg.c and sd.c.
    prd32(FJ_SCR,value);
    if (value[31]) $fatal(1,"slot still busy at issue");
    fj_issue("I",lba,0);
    fj_check_request("I",lba,0);
    fj_reply(lba,0,0);
    fj_scr("I",0,0);
    fj_issue("s",FJ_DEST,count);
    started=cyc;
    if (scenario==1) begin
        // A different command while busy must not take the slot.
        fj_scr("s",1,0);
        fj_issue("I",lba+1,0);
    end
    fj_check_request("s",FJ_DEST,count);
    fork
        begin
            fw_read(id,0,lba,count,1,fault);
        end
        begin
            if (mid) begin
                wait (fw_live && fw_words>=64);
                fj_interrupt(scenario==3);
                if (!fw_live || !dut.n64_scb.cfg_pending)
                    $fatal(1,"pending command lost during SD");
            end
        end
    join
    stopped=cyc;
    if (fw_seen || !dut.n64_scb.cfg_pending) $fatal(1,"early payload or completion");
    if (mid) begin
        unlock();
        if (!dut.n64_scb.cfg_unlock) $fatal(1,"recovery unlock failed");
        fj_scr("s",1,0);
        fj_issue("I",lba+1,0);
        fj_check_request("s",FJ_DEST,count);
    end
    if (scenario==1) fj_scr("s",1,0);
    // The 2.20.2 controller returns translated arguments on success. A
    // CMD18 DAT CRC failure is error class 2, detail 21. Write DATA first.
    reply_a=fault ? 32'h02000015 : 32'h02000000;
    reply_b=fault ? 0 : count;
    fj_reply(reply_a,reply_b,fault);
    completed=cyc;
    if (scenario==4 || scenario==5) begin
        fj_interrupt(scenario==5);
        unlock();
        if (!dut.n64_scb.cfg_unlock) $fatal(1,"late unlock failed");
    end
    while (cyc-started<delay_ticks) @(negedge clk);
    checked=cyc;
    fj_scr("s",0,fault);
    prd32(FJ_SCR+4,value);
    if (value !== reply_a) $fatal(1,"wrong DATA0 %x",value);
    prd32(FJ_SCR+8,value);
    if (value !== reply_b) $fatal(1,"wrong DATA1 %x",value);
    fj_scr("s",0,fault);
    readback=cyc;
    ok_to_read=!interrupted && !fault;
    if (ok_to_read) fw_bus(id,0,lba,count);
    if (fw_seen !== (ok_to_read ? count*256 : 0)) $fatal(1,"invalid publication");
    // Simulate returning to ordinary cartridge mode on the next boot.
    if (interrupted) rset(6,0);
    $display("FW_JOIN,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        id,lba,count,delay_ticks,scenario,fault,stopped-started,completed-started,
        checked-started,readback-checked,fw_words,fw_seen,reply_a);
endtask

task automatic fw_join_suite();
    string manifest;
    int f,n,rc,lba,count,ticks,scenario,fault;
    if (!$value$plusargs("FWJOIN=%s",manifest)) $fatal(1,"join input");
    f=$fopen(manifest,"r");
    if (!f || $fscanf(f,"%d",n)!=1 || n<1 || n>64) $fatal(1,"bad join manifest");
    fw_stage_only=1; fw_arm=2; fw_pause=28;
    for (int i=0;i<n;i++) begin
        rc=$fscanf(f,"%d %d %d %d %d",lba,count,ticks,scenario,fault);
        if (rc!=5 || count<1 || count>256 || ticks<0 || scenario<0 || scenario>5 ||
            fault<0 || fault>1) $fatal(1,"join vector %0d",i);
        fj_one(i,lba,count,ticks,scenario,fault);
    end
    $fclose(f);
    if (ram.viol || fails) $fatal(1,"fixture failed");
    $display("FW_JOIN_OK,%0d",n);
endtask
