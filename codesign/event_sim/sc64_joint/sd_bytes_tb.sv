`timescale 1ns/1ps
module sd_bytes_tb;
    reg clk=0, reset=1, q6=0, in_valid=0, out_ready=0;
    reg [7:0] data_in=0;
    wire in_ready, out_valid;
    wire [15:0] data_out;
    sd_bytes_center dut(.*);
    always #5 clk=~clk;
    reg [7:0] stream[0:150000];
    reg [15:0] expected[0:65535];
    integer mode, n, bits, i, j, w, code, short_form, d, base, b;
    integer cycles, ptr, received, random_state=32'h147d20df;
    reg [15:0] held;
    reg stall;
    initial begin
        $dumpfile("center.vcd");
        $dumpvars(1,sd_bytes_tb);
        for (mode=0; mode<4; mode=mode+1) begin
            q6=mode[0];
            n=q6 ? 256 : 65536;
            bits=0;
            for (i=0;i<n;i=i+1) begin
                d=(i*40503+313) & (n-1);
                expected[i]=d;
                w=q6 ? 2 : 4;
                short_form=1;
                for(j=0;j<4;j=j+1) begin
                    code=d>>(w*j);
                    if ((((code>>(w-1))^(code>>(w-2)))&1)==0) short_form=0;
                end
                stream[bits/8][bits%8]=short_form;
                bits=bits+1;
                for(j=0;j<4;j=j+1)
                    for(b=0;b<w-short_form;b=b+1) begin
                        stream[bits/8][bits%8]=d>>(w*j+b);
                        bits=bits+1;
                    end
            end
            while(bits%8!=0) begin stream[bits/8][bits%8]=0; bits=bits+1; end
            @(negedge clk);
            reset=1; in_valid=0; out_ready=0;
            @(negedge clk);
            reset=0;
            ptr=0; received=0; cycles=0; stall=0;
            while(received<n) begin
                if (mode==0 && cycles==100) $dumpoff;
                if (mode==3 && cycles==0) $dumpon;
                if(ptr<bits/8) data_in=stream[ptr];
                random_state=random_state*1664525+1013904223;
                in_valid=(ptr<bits/8) && (mode<2 || random_state[30:29]!=0);
                out_ready=(mode<2 || random_state[20:18]>2);
                @(posedge clk);
                if (stall && (!out_valid || held!==data_out)) $fatal(1,"unstable output");
                held=data_out;
                stall=out_valid && !out_ready;
                if(in_valid && in_ready) ptr=ptr+1;
                if(out_valid && out_ready) begin
                    if(data_out!==expected[received]) $fatal(1,"mode=%d i=%d expected=%x got=%x",mode, received,expected[received],data_out);
                    received=received+1;
                end
                cycles=cycles+1;
                if(cycles>n*12) $fatal(1,"no progress");
                @(negedge clk);
            end
            if(ptr!=bits/8) $fatal(1,"unconsumed data");
            $display("PASS mode=%0d groups=%0d input_bytes=%0d clocks=%0d",mode,n,ptr,cycles);
        end
        reset=1;
        @(negedge clk);
        if(out_valid || !in_ready) $fatal(1,"reset");
        $finish;
    end
endmodule
