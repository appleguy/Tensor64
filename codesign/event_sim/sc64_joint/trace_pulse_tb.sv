// Drive the sampled SD indication with the two possible busy fall orders.
// Independent fixture only. No console, card or external traffic.
module tb_pulse;
    logic clk=0,reset=1,ready=1,control=0,mark=0;
    logic [3:0] sd=0;
    logic [15:0] data=0;
    wire [15:0] st,word;
    wire [13:1] addr;
    wire valid;
    integer mode,base,id=0,n=0;
    always #5 clk=!clk;
    n64_trace recorder(.clk(clk),.reset(reset),.off(1'b0),.latch(1'b0),
        .latch_address(16'd0),.burst_end(1'b0),.burst_count(16'd0),.rd(1'b0),
        .sd(sd),.control_write(control),.marker_write(mark),.wdata(data),.status(st),
        .mem_write(valid),.mem_address(addr),.mem_wdata(word),.mem_ready(ready));
    always @(posedge clk) if (valid && ready) begin
        if (addr!==base+n || ^word===1'bx) $fatal(1,"torn or unknown write");
        $display("DATA,%0d,%0d,%0d",id,n,word);
        n=n+1;
    end
    task automatic cycles(input integer clocks);
        repeat(clocks) @(negedge clk);
    endtask
    task automatic arm;
        id=id+1; n=0;
        ready=1; mark=0; sd=0; data=16'h5400 | mode;
        control=1; cycles(1); control=0; cycles(6);
        if (st!==(16'h8000 | base)) $fatal(1,"status at arm");
    endtask
    task automatic close_case(input integer kind,lead,stall,width,intermediate);
        cycles(24);
        if (!st[15] || st[13] || st[12:0]!==base+n || valid)
            $fatal(1,"failed to drain");
        $display("CASE,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",id,kind,lead,stall,width,intermediate,st,n);
    endtask
    initial begin
        if (!$value$plusargs("MODE=%d",mode)) $fatal(1,"missing mode");
        base=mode==203 ? 'h804 : 'h800;
        // Set only the phase of the free-running divider in the 4-state model.
        recorder.prescale=0;
        cycles(12); reset=0; cycles(64);
        // Isolate a one- to eight-clock terminal level next to a marker.
        for (integer with_marker=0;with_marker<2;with_marker++)
        for (integer stall=0;stall<=4;stall+=4)
        for (integer lead=0;lead<8;lead++)
        for (integer width=1;width<=8;width++)
        for (integer last=1;last<=2;last++) begin
            arm();
            sd=2; cycles(9); sd=3; cycles(9);
            for (integer t=0;t<21;t++) begin
                mark=with_marker && t==0;
                data=16'hc074;
                ready=(t>=stall);
                sd=t<lead ? 3 : t<lead+width ? last : 0;
                cycles(1);
            end
            close_case(with_marker,lead,stall,width,last);
        end
        // Force a delay longer than the available slow timer. The first
        // state is held stable, so state compression alone cannot detect it.
        arm(); ready=0; sd=2; cycles(8193*32); ready=1; cycles(12);
        sd=0; close_case(2,0,8193*32,0,0);
        // Two marker requests 181 core clocks apart while the preceding event is blocked.
        arm(); ready=0; sd=2; cycles(10);
        data=16'h1b10; mark=1; cycles(1); mark=0; cycles(180);
        data=16'h1b11; mark=1; cycles(1); mark=0; cycles(8);
        ready=1; cycles(12); sd=0; close_case(3,0,200,0,0);
        $display("PULSE_OK");
        $finish;
    end
endmodule
