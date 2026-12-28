// Independent checks of first receive and successful list retirement pulses.
// Inputs represent the registered status word sampled by n64_top.
module tb_phase;
    logic clk=0,reset=1,off=0,ready=1,command=0,marker=0;
    logic rx=0,enabled=1,busy=0,head=1;
    logic [3:0] sd=0;
    logic [15:0] data=0;
    wire [15:0] status,payload;
    wire [13:1] address;
    wire valid;
    integer n=0,base;
    always #5 clk=!clk;
    n64_trace recorder(.clk(clk),.reset(reset),.off(off),.latch(1'b0),
        .latch_address(16'd0),.burst_end(1'b0),.burst_count(16'd0),.rd(1'b0),
        .sd(sd),.control_write(command),.marker_write(marker),.wdata(data),.status(status),
        .rx_write(rx),.list_on(enabled),.list_busy(busy),.head_bit(head),
        .mem_write(valid),.mem_address(address),.mem_wdata(payload),.mem_ready(ready));
    always @(posedge clk) if (valid && ready) begin
        if (address!==base+n || ^payload===1'bx) $fatal(1,"wrong output or address");
        $display("HALF,%0d,%0d",n,payload);
        n=n+1;
    end
    task automatic step(input integer ticks);
        repeat(ticks) @(negedge clk);
    endtask
    task automatic arm(input integer mode,offset);
        n=0; base=offset; command=1; data=16'h5400|mode;
        step(1); command=0; step(6);
        if (status!==(16'h8000|offset)) $fatal(1,"incorrect initial status");
        $display("BEGIN,%0d",mode);
    endtask
    task automatic finish_case(input integer lost);
        step(12);
        if (status!==(16'h8000|(lost<<14)|(base+n)) || valid)
            $fatal(1,"unexpected status %h",status);
        $display("END_CAPTURE,%0d,%0d",n,status);
        data=16'h5400;command=1;step(1);command=0;step(4);
        if (status!==16'h0800) $fatal(1,"failed to clear flags");
    endtask
    task automatic receive;
        rx=1;step(1);rx=0;step(7);
    endtask
    initial begin
        recorder.prescale=0;
        step(4); reset=0; step(64);
        arm(233,'h808);
        // Reinitializing an idle list with an odd cursor is not retirement.
        head=0;step(5);head=1;step(5);
        busy=1;sd=2;step(6);sd=3;step(5000);
        receive();receive();receive();
        sd=2;step(7);sd=0;step(4120);
        head=0;busy=0;step(10);
        // Another transfer with a short header for both events.
        busy=1;sd=2;step(8);sd=3;step(10);receive();
        sd=1;step(8);sd=0;step(10);busy=0;head=1;
        finish_case(0);
        // The level-only control ignores these probes.
        arm(203,'h804);
        busy=1;sd=3;step(9);receive();sd=0;step(10);head=0;busy=0;
        finish_case(0);
        // The first-byte pulse conflicts with a pending marker.
        arm(235,'h806);
        sd=3;step(9);marker=1;data=16'hdf07;rx=1;step(1);
        marker=0;rx=0;step(10);sd=0;
        finish_case(1);
        // A marker stalled on the port obstructs a retirement.
        arm(235,'h806);
        ready=0;busy=1;marker=1;data=16'hd811;step(1);marker=0;step(6);
        busy=0;head=1;step(3);ready=1;
        finish_case(1);
        // A cancelled job and the following disabled cursor reset.
        arm(235,'h806);
        busy=1;sd=3;step(8);receive();sd=0;step(12);
        busy=0;enabled=0;head=0;
        finish_case(0);
        $display("PHASE_OK");
        $finish;
    end
endmodule
