// Assert the synchronous core reset around one fabricated CPU write.
// The clock keeps running. There is no card, firmware or external interface.
module tb_ram;
    logic clk=0,reset=1;
    always #5 clk=!clk;
    // LOCAL_CORE
    wire ia,da;
    wire [31:0] ir,dr;
    original_ram gold(clk,ibus_cycle,dbus_cycle,dbus_write,ibus_addr,dbus_addr,
                      dbus_wdata,dbus_wmask,ia,da,ir,dr);
    candidate_ram trial(clk,ibus_cycle,dbus_cycle,dbus_write,ibus_addr,dbus_addr,
                        dbus_wdata,dbus_wmask,ibus_ack,dbus_ack,ibus_rdata,dbus_rdata);
    localparam [31:0] OLD=32'hccaa5500;
    integer clocks=0,boots=0;
    always @(posedge clk) begin
        clocks++;
        if (clocks>30000) $fatal(1,"reset test timeout");
        if (ia!==ibus_ack || da!==dbus_ack) $fatal(1,"changed acknowledgment");
        if (ibus_cycle && dbus_cycle) $fatal(1,"simultaneous cycles");
        if (ibus_cycle && ibus_ack && ir!==ibus_rdata) $fatal(1,"different instruction");
    end
    task automatic tick;
        @(negedge clk);
    endtask
    task automatic put(input int i,input logic [31:0] value);
        gold.ram[i]=value;
        trial.ram[i]=value;
    endtask
    task automatic start;
        reset=0;
        tick();
        while (!(ibus_cycle && ibus_ack)) tick();
        if (ibus_addr!==32'h80000000 || ibus_rdata!==32'h800000b7)
            $fatal(1,"wrong first fetch");
        boots++;
    endtask
    task automatic interrupt(input logic [2:0] width,input logic [11:0] offset,input int phase);
        logic [31:0] expected;
        logic [3:0] mask;
        logic after_request,after_ack,held;
        reset=1;
        repeat(6) tick();
        put(0,32'h800000b7);
        put(1,32'h6a955137);
        put(2,32'h67b10113);
        put(3,{offset[11:5],5'd2,5'd1,width,offset[4:0],7'h23});
        put(4,32'h0000006f);
        put(480,OLD);
        start();
        while (!dbus_cycle) tick();
        mask=(width==2 ? 4'b1111 : width==1 ? 4'b0011 : 4'b0001)<<offset[1:0];
        if (dbus_addr[31:2]!==30'h200001e0 || dbus_wmask!==mask || !dbus_write || dbus_ack)
            $fatal(1,"not the planned store");
        expected=OLD;
        for (int i=0;i<4;i++)
            if (mask[i]) expected[i*8 +: 8]=dbus_wdata[i*8 +: 8];
        if (^expected===1'bx || expected===OLD) $fatal(1,"no visible store");
        if (phase==0) reset=1;
        tick();
        if (gold.ram[480]!==expected || dbus_ack!==1) $fatal(1,"original request failed");
        after_request=(trial.ram[480]===expected);
        if (!after_request && trial.ram[480]!==OLD) $fatal(1,"partial request");
        if (phase==1) reset=1;
        held=dbus_cycle;
        tick();
        if (phase==2) reset=1;
        after_ack=(trial.ram[480]===expected);
        repeat(6) tick();
        if (gold.ram[480]!==expected ||
            trial.ram[480]!== (after_ack ? expected : OLD)) $fatal(1,"changed during reset");
        start();
        if (trial.ram[480]!== (after_ack ? expected : OLD)) $fatal(1,"changed at restart");
        $display("RESET,%0d,%0d,%0d,%0d,%0d",phase,mask,held,after_request,after_ack);
    endtask
    initial begin
        for (int p=0;p<3;p++) begin
            interrupt(2,1920,p);
            for (int b=0;b<2;b++) interrupt(1,1920+2*b,p);
            for (int b=0;b<4;b++) interrupt(0,1920+b,p);
        end
        $display("RESTART,%0d,%0d",clocks,boots);
        $display("RESET_OK");
        $finish;
    end
endmodule
