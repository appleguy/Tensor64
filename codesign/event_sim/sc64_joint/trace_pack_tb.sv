// Standalone opt-in trace test. No changes or drives on the cart pins.
module tb_pack;
    logic clk=0, reset=1, off=0, control=0, marker=0;
    logic [3:0] sd=0;
    logic [15:0] data=0;
    wire [15:0] status, payload;
    wire [13:1] addr;
    logic [15:0] observed [0:4095];
    logic ready=1;
    wire valid;
    integer count=0;
    integer k,words;
    always #5 clk=!clk;
    n64_trace uut(.clk(clk),.reset(reset),.off(off),.latch(1'b0),.latch_address(16'd0),
        .burst_end(1'b0),.burst_count(16'd0),.rd(1'b0),.sd(sd),.control_write(control),
        .marker_write(marker),.wdata(data),.status(status),.mem_write(valid),
        .mem_address(addr),.mem_wdata(payload),.mem_ready(ready));
    always @(posedge clk) if (valid && ready && !reset && !off) begin
        if (addr!==13'h804+count || count>=4092)
            $fatal(1,"trace memory escaped capture or repeated an address");
        observed[count]=payload;
        count=count+1;
    end
    task automatic wait_cycles(input integer n);
        repeat(n) @(negedge clk);
    endtask
    task automatic arm;
        count=0;
        data=16'h54cb;
        control=1;
        wait_cycles(1);
        control=0;
        wait_cycles(2);
        if (status!==16'h8804) $fatal(1,"wrong origin");
    endtask
    task automatic mark(input logic [15:0] v);
        marker=1; data=v;
        wait_cycles(1);
        marker=0;
        wait_cycles(8);
    endtask
    initial begin
        wait_cycles(4); reset=0;
        arm();
        // Exhaust every 4-bit value, including error and clock stop.
        // Introduce three clocks of memory backpressure on each transition.
        for (k=1;k<=16;k=k+1) begin
            ready=0;
            sd=k[3:0];
            wait_cycles(3);
            if (!valid) $fatal(1,"missing write under backpressure");
            ready=1;
            wait_cycles(6);
        end
        words=0;
        for (k=1;k<=16;k=k+1) begin
            if (k[3:0]<4) begin
                if (observed[words][15:13]!==k[2:0]) $fatal(1,"bad common state");
                words=words+1;
            end else begin
                if (observed[words][15:13]!==5 || observed[words+1]!==k)
                    $fatal(1,"bad exceptional state");
                words=words+2;
            end
            $display("LEVEL,%0d,%0d",k[3:0],words);
        end
        if (count!==28) $fatal(1,"wrong number of stored halfwords");
        arm();
        for (k=0;k<2045;k=k+1) mark(k[15:0]);
        if (count!==4090 || status!==16'h97fe) $fatal(1,"wrong near-full position");
        sd=1;
        wait_cycles(2);
        // The next SD level is eligible exactly as the last single finishes.
        sd=12;
        wait_cycles(12);
        mark(16'ha8bc);
        if (status!==16'hb7ff || count!==4091 || observed[4090][15:13]!==1)
            $fatal(1,"partial exceptional pair at end");
        arm();
        ready=0; sd=9; wait_cycles(4);
        if (!valid) $fatal(1,"no pending transaction");
        off=1; wait_cycles(2);
        off=0; ready=1; wait_cycles(6);
        if (count || valid || status[15]) $fatal(1,"pending write survived lock");
        arm();
        ready=0; sd=4; wait_cycles(4);
        reset=1; wait_cycles(2);
        ready=1; reset=0; wait_cycles(6);
        if (count || valid || status!==16'h0800) $fatal(1,"pending write survived reset");
        arm();
        mark(16'hc004);
        if (status!==16'h8806 || observed[0][15:13]!==4 || observed[1]!==16'hc004)
            $fatal(1,"re-arm after reset failed");
        if ($test$plusargs("LOSS")) begin
            // Lose a one-clock terminal level as a marker takes priority.
            // Disable and reset stop writes. A fresh control clears lost.
            sd=0; wait_cycles(10);
            for (integer cycle=0; cycle<2; cycle=cycle+1) begin
                arm();
                sd=3; wait_cycles(8);
                data=16'hceef; marker=1; sd=2; wait_cycles(1);
                marker=0; sd=0; wait_cycles(12);
                if (status!==16'hc808 || count!==4 || observed[2]!==16'hceef)
                    $fatal(1,"silent terminal loss or changed payload");
                if (cycle==0) off=1;
                else reset=1;
                wait_cycles(4);
                reset=0; off=0; wait_cycles(2);
                if (status!==(cycle==0 ? 16'h4808 : 16'h4800) || valid)
                    $fatal(1,"incorrect interruption status");
                $display("LOSS_CLEAR,%0d,%0d",cycle,status);
                data=16'h5400; control=1; wait_cycles(1); control=0; wait_cycles(3);
                if (status!==16'h0800) $fatal(1,"stale loss after explicit disarm");
                arm(); mark(16'h11fd);
                if (status!==16'h8806 || count!==2 || observed[1]!==16'h11fd)
                    $fatal(1,"could not rearm after loss");
            end
        end
        $display("PACK_LEVELS_OK");
        $finish;
    end
endmodule
