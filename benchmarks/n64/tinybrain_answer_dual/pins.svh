// Use stock firmware phase ordering and the accepted FAST PI waveforms.
int tb_dual_sd_page, tb_dual_pi_page, tb_dual_fast_stores;
always @(negedge clk) if (fw_live && dut.n64_top_inst.n64_pi_inst.fast_sel &&
                         {cs,ras,cas,we} == 4'b0100)
    tb_dual_fast_stores++;
task automatic tb_dual_pair(input int page, input int a, input int na,
                            input int b, input int nb, input int delay_words);
    int during_start,during_end;
    logic [31:0] dest;
    fw_stage_only=1; fw_arm=2; fw_pause=28;
    tb_dual_sd_page=page;
    fw_read(0,0,a,na,1,0);
    tb_dual_pi_page=page;
    tb_dual_sd_page=page^1;
    dest=32'h12000000 + (tb_dual_sd_page << 17);
    fj_issue("I",b,0);
    fj_check_request("I",b,0);
    fj_reply(b,0,0);
    fj_scr("I",0,0);
    fj_issue("s",dest,nb);
    fj_check_request("s",dest,nb);
    tb_dual_fast_stores=0;
    fork
        fw_read(1,0,b,nb,1,0);
        begin
            // For the short-head-start case wait only for SD launch. The
            // longer diagnostic ensures the existing transfer has shifted.
            wait (fw_live && fw_words>=delay_words);
            fj_scr("s",1,0);
            during_start=fw_words;
            fw_bus(2,0,a,na);
            during_end=fw_words;
            fj_scr("s",1,0);
            if (fw_seen!=na*256) $fatal(1,"missing old-page words");
        end
    join
    fj_check_request("s",dest,nb);  // SPI is free again after the firmware task.
    fj_reply(32'h02000000 + (tb_dual_sd_page << 17),nb,0);
    fj_scr("s",0,0);
    tb_dual_pi_page=tb_dual_sd_page;
    fw_seen=0;
    fw_bus(3,0,b,nb);
    if (fw_seen!=nb*256 || ram.viol || fails) $fatal(1,"bad completion");
    $display("DUAL_PIN,%0d,%0d,%0d,%0d,%0d,%0d,%0d",page,na,nb,delay_words,during_start,during_end,tb_dual_fast_stores);
endtask

task automatic tb_dual_suite();
    tb_dual_pair(0,137,13,25,25,0);
    tb_dual_pair(1,397,25,715,13,64);
    $display("DUAL_PIN_OK");
endtask
