// Use the sd_list module in the original Image C sd_top.sv unchanged.
// Ready/idle card model. Check guest descriptor issue, then stop after HEAD.
// The last two cases reproduce the unsafe early shutdown for contrast.
`timescale 1ns/1ps
module sd_bytes_list_tb;
    bit clk, reset, off, write, ring_write;
    bit [8:0] address;
    bit [15:0] wdata;
    bit cmd_busy, cmd_error, dat_busy, dat_error, card_busy, dma_busy;
    wire [31:0] status, seq_wdata;
    wire [2:0] seq_reg;
    wire share, seq_write;
    integer cycle=0, writes=0, mode, n, run, job, regno, delay_cycles, late;
    integer words[0:11];
    wire seq_ready = (cycle % 5 != 0);
    sd_list dut(.*);
    always #5 clk=!clk;
    always @(posedge clk) begin
        cycle<=cycle+1;
        if(cycle>50000) $fatal(1,"stuck");
        if(seq_write && seq_ready) begin
            if(!dut.on) late=late+1;
            job=writes/7;
            regno=writes%7;
            if (job>=n || seq_reg !== (regno==6 ? 5 : regno)) $fatal(1,"bad index");
            if (regno<4 && seq_wdata!==words[4*job+regno]) $fatal(1,"descriptor %d %d %h",job,regno,seq_wdata);
            if (regno>=4 && seq_wdata[9:0] !== (regno==4 ? 5 : regno==5 ? 18 : 12)) $fatal(1,"command");
            writes=writes+1;
        end
    end
    task automatic poke(input bit ring, input integer a,input integer data);
        @(negedge clk); write=!ring; ring_write=ring; address=a; wdata=data;
        @(negedge clk); write=0; ring_write=0;
    endtask
    task automatic descriptor(input integer i, input integer sectors, input integer slot, input integer lba);
        words[4*i]=(sectors-1)*16+5;
        words[4*i+1]='h2020000+512*slot;
        words[4*i+2]=sectors*512;
        words[4*i+3]=lba;
    endtask
    task automatic launch(input integer kind);
        reset=1; off=0;
        repeat(4) @(negedge clk);
        reset=0; writes=0; late=0; n=kind ? 2 : 3;
        if (kind==0) begin
            descriptor(0,99,1,15864053);
            descriptor(1,99,105,15864152);
            descriptor(2,6,210,15864251);
        end else begin
            descriptor(0,128,4,15736517);
            descriptor(1,17,137,15736645);
        end
        poke(0,1,'h5353);
        wait(status=='h80000000);
        for (integer i=0;i<n*4;i=i+1) begin
            poke(1,2*i,words[i]>>16);
            poke(1,2*i+1,words[i]);
        end
        poke(0,3,n);
    endtask
    initial begin
        for (run=0;run<32;run=run+1) begin
            launch(run%2);
            wait(status==('h80000000|(n<<16)|n));
            repeat(1+run/2) @(negedge clk);
            if(status!==('h80000000|(n<<16)|n)) $fatal(1,"second read");
            poke(0,1,0);
            repeat(80) @(negedge clk);
            if(late || writes!=7*n || status!==((n<<16)|n) || share || seq_write) $fatal(1,"drain");
        end
        $display("PASS 32 drained lists, exact descriptors, zero late writes");
        for(mode=0;mode<2;mode=mode+1) begin
            launch(0);
            if(mode==0) off=1;
            else begin
                // Decode a software stop on the final wait of descriptor 0.
                // It takes effect one clock later at the next idle boundary.
                while(dut.state!=dut.S_STOP_WAIT) @(negedge clk);
                write=1; address=1; wdata=0;
                @(negedge clk); write=0;
            end
            repeat(100) @(negedge clk);
            if(!late) $fatal(1,"expected early stop hazard");
            $display("REPRODUCED early mode=%0d writes_after_on_cleared=%0d",mode,late);
        end
        $finish;
    end
endmodule
