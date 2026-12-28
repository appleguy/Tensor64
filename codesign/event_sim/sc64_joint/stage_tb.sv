// Simulate the memory section extracted from mcu_top by stage_test.py.
// Only the SPI and bus interfaces are driven. Verify output data independently.
module tb_stage;
    logic clk=0,reset=1;
    always #5 clk=!clk;
    logic [7:0] address;
    logic mem_write=0,mem_read=0,mem_word_select;
    logic [15:0] mem_wdata,mem_rdata;
    logic bus_request,bus_ack=0,bus_write;
    logic [1:0] bus_wmask;
    logic [26:0] bus_address;
    logic [15:0] bus_wdata,bus_rdata;
    // MCU_CONTROLLER

    logic [15:0] expected[0:511];
    integer stalls=0,held=0,puts=0,defer_count=0,duplicate=0,checked=0,tx=0,rx=0;
    integer stops=0,starts=0,aborts=0,bus_wait=0;
    logic [15:0] last_spi_value;
    function automatic [15:0] pattern(input integer x,seed);
        pattern = 16'((x*7919) ^ (x<<11) ^ (x*seed*73) ^ (seed*1181));
    endfunction
    task automatic clock1;
        @(negedge clk);
    endtask
    task automatic spi(input integer j);
        address=8'(j>>1);
        mem_word_select=j[0];
    endtask
    task automatic idle;
        mem_read=0;mem_write=0;
        // Increment the physical SPI address on odd halfwords, as mcu_top does.
        if (mem_word_select) address=address+1'b1;
    endtask
    task automatic fill;
        for (integer i=0;i<512;i++) begin
            spi(i);mem_write=1;mem_wdata=pattern(i,1);
            expected[i]=mem_wdata;
            clock1();idle();
            repeat(3) clock1();
        end
    endtask
    task automatic scan;
        for (integer i=0;i<512;i++) begin
            spi(i);mem_read=1;
            clock1();idle();
            if (mem_rdata!==expected[i]) $fatal(1,"SPI word %0d: %h != %h",i,mem_rdata,expected[i]);
            checked++;
            repeat(3) clock1();
        end
    endtask
    task automatic start(input bit direction,input integer n);
        mem_length=9'(n-1);mem_direction=direction;mem_address=32'h3210;
        mem_start=1;clock1();mem_start=0;
        if (!mem_busy || bus_request || mem_counter!=0) $fatal(1,"launch");
        starts++;
    endtask
    task automatic run_dma(input bit direction,overlap,input integer n,limit,seed);
        integer j,t;
        logic [15:0] answer;
        start(direction,n);
        for (integer i=0;i<limit;i++) begin
            j=(i+259+(i%8==6 ? 1 : 0))&511;
            answer=expected[i];
            if (direction && overlap && (i%4)==0) begin
                spi(j);mem_read=1;
                clock1();idle();
                if (bus_request || !mem_busy || mem_rdata!==expected[j]) $fatal(1,"read priority");
                stalls++;
            end
            clock1();
            if (!bus_request || bus_write!==direction || bus_address!=('h3210+2*i) ||
                    bus_wmask!=3 || (direction && bus_wdata!==answer)) $fatal(1,"request %d",i);
            if (direction && overlap && (i%4)==0 && mem_rdata!==expected[j])
                $fatal(1,"lost return to SPI at switch");
            if (overlap && (i%4)==1) begin
                spi(j);mem_read=1;
                clock1();idle();
                last_spi_value=expected[j];
                if (mem_rdata!==last_spi_value || (direction && bus_wdata!==answer))
                    $fatal(1,"stolen read data");
                held++;
            end
            t=1+(i*7+seed)%11;
            repeat(t) begin
                clock1();
                if (!bus_request || (direction && bus_wdata!==answer)) $fatal(1,"request drift");
                if (overlap && (i%4)==1 && mem_rdata!==last_spi_value) $fatal(1,"SPI data drift");
                bus_wait++;
            end
            if (limit<n && i==limit-1) begin
                mem_stop=1;clock1();mem_stop=0;stops++;
            end
            if (!direction && overlap && (i%4)==2) begin
                spi(j);mem_write=1;mem_wdata=pattern(j,seed+3);
                expected[j]=mem_wdata;
                defer_count++;
            end
            if (!direction && overlap && (i%4)==3) begin
                spi(i);mem_write=1;mem_wdata=pattern(i,seed+8);
                duplicate++;
            end
            bus_rdata=pattern(i,seed);bus_ack=1;
            if (!direction) begin expected[i]=bus_rdata;rx++;end
            else tx++;
            clock1();
            bus_ack=0;idle();
            if (bus_request || (mem_busy!==(i+1<limit))) $fatal(1,"bus termination");
            if (!direction && overlap && (i%4)==2) puts++;
        end
        repeat(4) clock1();
        scan();
    endtask
    task automatic interrupt(input bit direction);
        start(direction,17);
        clock1();
        if (!bus_request) $fatal(1,"reset setup");
        reset=1;clock1();reset=0;clock1();
        if (mem_busy || bus_request || mem_stop_pending) $fatal(1,"reset did not clear request");
        aborts++;scan();
    endtask
    initial begin
        mem_start=0;mem_stop=0;mem_direction=0;mem_length=0;mem_address=0;
        spi(0);mem_wdata=0;bus_rdata=0;
        repeat(3) clock1();reset=0;
        fill();scan();
        run_dma(1,0,512,512,2);
        run_dma(0,0,512,512,3);
        run_dma(1,1,512,512,4);
        run_dma(0,1,512,512,5);
        run_dma(1,1,511,11,6);
        run_dma(0,1,511,11,7);
        interrupt(1);interrupt(0);
        run_dma(0,0,1,1,8);
        run_dma(1,0,1,1,9);
        $display("STAGE,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                 starts,stops,aborts,tx,rx,checked,stalls,held,defer_count,duplicate,bus_wait,puts);
        $display("STAGE_OK");
        $finish;
    end
endmodule
