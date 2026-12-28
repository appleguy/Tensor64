`timescale 1ns/1ps
module tb_vendor;
    reg clk=0;
    always #5 clk=~clk;
    GSR GSR_INST(1'b1);
    PUR PUR_INST(1'b1);

    reg [31:0] dbus_addr=32'h80000000, dbus_wdata=0;
    reg [3:0] dbus_wmask=0;
    reg dbus_write=0, dbus_cycle=0;
    reg ibus_ack=0, ibus_cycle=0;
    wire [8:0] ram_addr=dbus_addr[10:2];
    wire [31:0] ram_output;
    // INSERT_LOCAL_PAIR

    // This oracle performs ordinary 32-bit writes with four byte enables.
    reg [31:0] expected[0:511];
    int init_reads=0, checks=0, adjacent=0, full_reads=0, changes=0;
    function automatic [31:0] pattern(input int address);
        pattern=(address * 32'h78563413) ^ 32'hde19a54c;
    endfunction

    task automatic verify(input int address);
        if (ram_output!==expected[address])
            $fatal(1,"unexpected local word at %0d (enable %h) got %h expected %h",
                   address,dbus_wmask,ram_output,expected[address]);
    endtask

    initial begin
        repeat (8) @(negedge clk);
        for (int i=0; i<512; i++) begin
            expected[i]=pattern(i);
            dbus_addr=32'h80000000+i*4;
            @(negedge clk);
            verify(i);
            init_reads++;
        end
        for (int mask=0; mask<16; mask++) begin
            for (int j=0; j<512; j++) begin
                // Walk the array out of order. Toggle every data bit so a
                // missing or unintended byte update is always visible.
                int address;
                address=(j*103+mask*37)%512;
                dbus_addr=32'h80000000+address*4;
                dbus_wmask=mask;
                dbus_wdata=~expected[address];
                dbus_cycle=1;
                dbus_write=1;
                @(negedge clk);
                verify(address^1);
                adjacent++;
                for (int b=0; b<4; b++) if (dbus_wmask[b]) begin
                    expected[address][8*b+:8]=dbus_wdata[8*b+:8];
                    changes++;
                end
                dbus_cycle=0;
                dbus_write=0;
                @(negedge clk);
                verify(address);
                checks++;
            end
            for (int i=0; i<512; i++) begin
                dbus_addr=32'h80000000+i*4;
                @(negedge clk);
                verify(i);
                full_reads++;
            end
        end
        $display("VENDOR,%0d,%0d,%0d,%0d,%0d",init_reads,checks,adjacent,full_reads,changes);
        $finish;
    end
endmodule
