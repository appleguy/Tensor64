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
    bit draining=0;
    always @(posedge clk) begin
        clocks++;
        if (clocks>30000) $fatal(1,"reset test timeout");
        if ((!draining && ia!==ibus_ack) || da!==dbus_ack) $fatal(1,"changed acknowledgment");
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
    task automatic start(input logic [31:0] first_word);
        reset=0;
        tick();
        while (!(ibus_cycle && ibus_ack)) tick();
        if (ibus_addr!==32'h80000000 || ibus_rdata!==first_word)
            $fatal(1,"wrong first fetch");
        boots++;
    endtask
    task automatic interrupt(input logic [2:0] width,input logic [11:0] offset,input int phase,
                             input bit pulse,input int target);
        logic [31:0] expected,prior;
        int overlap=0;
        logic [3:0] mask;
        logic after_request,after_ack,held;
        reset=1;
        repeat(6) tick();
        draining=0;
        put(0,32'h800000b7);
        put(1,32'h6a955137);
        put(2,32'h67b10113);
        put(3,{offset[11:5],5'd2,5'd1,width,offset[4:0],7'h23});
        put(4,32'h0000006f);
        put(480,OLD);
        prior=gold.ram[target];
        start(32'h800000b7);
        while (!dbus_cycle) tick();
        mask=(width==2 ? 4'b1111 : width==1 ? 4'b0011 : 4'b0001)<<offset[1:0];
        if (dbus_addr[31:2]!==30'h20000000+target || dbus_wmask!==mask || !dbus_write || dbus_ack)
            $fatal(1,"not the planned store");
        expected=prior;
        for (int i=0;i<4;i++)
            if (mask[i]) expected[i*8 +: 8]=dbus_wdata[i*8 +: 8];
        if (^expected===1'bx || expected===prior) $fatal(1,"no visible store");
        if (phase==0) reset=1;
        tick();
        if (gold.ram[target]!==expected || dbus_ack!==1) $fatal(1,"original request failed");
        after_request=(trial.ram[target]===expected);
        if (!after_request && trial.ram[target]!==prior) $fatal(1,"partial request");
        if (phase==1) reset=1;
        held=dbus_cycle;
        if (pulse && phase==0) begin
`ifndef CHECK_DIRECT_PAIR
            draining=1;
`endif
            reset=0;
            #1;
            overlap=ibus_cycle;
        end
        tick();
        if (phase==2) reset=1;
        after_ack=(trial.ram[target]===expected);
        if (!pulse) repeat(6) tick();
        else if (phase==2) tick();
        if (gold.ram[target]!==expected ||
            trial.ram[target]!== (after_ack ? expected : prior)) $fatal(1,"changed during reset");
`ifdef CHECK_DIRECT_PAIR
        if (pulse && phase==0 && ibus_ack) begin
            if (ibus_addr!==32'h80000000 || ibus_rdata!==(target==0 ? expected : 32'h800000b7))
                $fatal(1,"wrong first fetch after interrupted store");
            boots++;
        end else
`else
        if (pulse && phase==0 && ibus_ack) $fatal(1,"acknowledged unread word");
`endif
        start(target==0 ? expected : 32'h800000b7);
        if (trial.ram[target]!== (after_ack ? expected : prior)) $fatal(1,"changed at restart");
        if (pulse) $display("PULSE,%0d,%0d,%0d,%0d,%0d",phase,mask,target,overlap,after_ack);
        else $display("RESET,%0d,%0d,%0d,%0d,%0d",phase,mask,held,after_request,after_ack);
    endtask
    task automatic group(input bit pulse,input int target);
        for (int p=0;p<3;p++) begin
            interrupt(2,4*target,p,pulse,target);
            for (int b=0;b<2;b++) interrupt(1,4*target+2*b,p,pulse,target);
            for (int b=0;b<4;b++) interrupt(0,4*target+b,p,pulse,target);
        end
    endtask
    initial begin
        group(0,480);
`ifdef CHECK_DIRECT_PAIR
        group(1,480);
        group(1,0);
`elsif CHECK_PENDING
        group(1,480);
        group(1,0);
`endif
        $display("RESTART,%0d,%0d",clocks,boots);
        $display("RESET_OK");
        $finish;
    end
endmodule
