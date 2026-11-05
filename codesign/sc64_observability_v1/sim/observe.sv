// SPDX-License-Identifier: GPL-3.0-or-later
// T-37 measurement schema. All inputs are passive, synchronous observation taps.
// TARGETS=1 is the recommended SDRAM profile; TARGETS=7 is the full bank.
module sc64_observe #(
    parameter TARGETS=1, parameter WIDTH=32, parameter AGE_WIDTH=16
) (
    input clk, reset, arm, freeze,
    input [11:0] raw, owned, done,
    input [5:0] sd_bytes,
    input [2:0] pi_pending,
    input pi_busy, sd_busy, pi_sdram, pi_flash,
    input read_wait, read_empty, read_repeat,
    input write_wait, write_full, write_repeat,
    input [2:0] service,
    input sd_full, sd_overflow, sd_clock_stop, sd_error,
    input sd_start, sd_stop,
    input [6:0] index,
    output reg [31:0] data,
    output reg active, valid,
    output reg [15:0] sequence_id,
    output reg [76:0] overflow,
    output reg [2:0] clipped,
    output reg partial,
    output [2463:0] bank,
    output [95:0] ages
);
    reg [WIDTH-1:0] count [0:76];
    reg [1:0] inc [0:76];
    reg [AGE_WIDTH-1:0] age [0:2], maximum [0:2];
    reg tracking, overlap_seen, censored;
    reg previous_error, previous_busy, operation, incomplete;
    wire pending = |pi_pending;
    wire [2:0] running = {write_wait && sd_busy, read_wait && sd_busy, pending};
    wire [AGE_WIDTH-1:0] pi_duration = age[0] == {AGE_WIDTH{1'b1}} ? age[0] : age[0]+1'b1;
    wire latency_done = pending && |done[2:0] && !censored && (overlap_seen || sd_busy);
    integer i,t,r,b;
    reg [WIDTH:0] sum;
    function automatic enabled(input integer n);
        integer target;
        begin
            target=-1;
            if (n<36) target=n%3;
            else if (n<42) target=(n-36)%3;
            else if (n<48) target=(n-42)/2;
            enabled=target<0 ? 1'b1 : ((TARGETS >> target)&1)!=0;
        end
    endfunction
    always_comb begin
        for (integer n=0;n<77;n=n+1) inc[n]=0;
        for (integer rr=0;rr<4;rr=rr+1) begin
            for (integer tt=0;tt<3;tt=tt+1) begin
                inc[rr*3+tt]={1'b0,owned[rr*3+tt]};
                inc[12+rr*3+tt]={1'b0,raw[rr*3+tt] && !owned[rr*3+tt]};
                inc[24+rr*3+tt]={1'b0,done[rr*3+tt]};
            end
        end
        for (integer tt=0;tt<3;tt=tt+1) begin
            inc[36+tt]=sd_bytes[tt*2+:2];
            inc[39+tt]=pi_busy ? sd_bytes[tt*2+:2] : 2'b0;
            inc[42+tt*2]={1'b0,pi_pending[tt] && owned[6+tt]};
            inc[43+tt*2]={1'b0,pi_pending[tt] && owned[9+tt]};
        end
        inc[48]=1; inc[49]={1'b0,pi_busy}; inc[50]={1'b0,sd_busy};
        inc[51]={1'b0,pi_busy && sd_busy};
        inc[52]={1'b0,raw[9] && pi_sdram && !owned[9]};
        inc[53]={1'b0,raw[10] && pi_flash && !owned[10]};
        if (latency_done) begin
            if (pi_duration<=2) inc[54]=1;
            else if (pi_duration<=4) inc[55]=1;
            else if (pi_duration<=8) inc[56]=1;
            else if (pi_duration<=16) inc[57]=1;
            else if (pi_duration<=32) inc[58]=1;
            else if (pi_duration<=64) inc[59]=1;
            else if (pi_duration<=128) inc[60]=1;
            else inc[61]=1;
        end
        inc[62]={1'b0,read_wait && sd_busy}; inc[63]={1'b0,read_empty && sd_busy};
        inc[64]={1'b0,read_repeat && sd_busy};
        inc[65]={1'b0,write_wait && sd_busy}; inc[66]={1'b0,write_full && sd_busy};
        inc[67]={1'b0,write_repeat && sd_busy};
        inc[68]={1'b0,pi_pending[0] && owned[0] && service[0]};
        inc[69]={1'b0,pi_pending[0] && owned[0] && service[1]};
        inc[70]={1'b0,pi_pending[0] && owned[0] && service[2]};
        inc[71]={1'b0,sd_full}; inc[72]={1'b0,sd_overflow};
        inc[73]={1'b0,sd_clock_stop}; inc[74]={1'b0,sd_error && !previous_error};
        inc[75]={1'b0,sd_start};
        inc[76]={1'b0,previous_busy && !sd_busy && operation && !incomplete && !sd_stop && !sd_error};
    end
    always_ff @(posedge clk) begin
        if (reset || (!freeze && arm)) begin
            for (i=0;i<77;i=i+1) count[i]<=0;
            for (i=0;i<3;i=i+1) begin age[i]<=0; maximum[i]<=0; end
            overflow<=0; clipped<=0; tracking<=0; overlap_seen<=0;
            censored<=pending; previous_error<=sd_error; previous_busy<=sd_busy;
            operation<=0; incomplete<=sd_busy;
            active<=!reset; valid<=0; partial<=!reset && (pending || |running || sd_busy);
            if (reset) sequence_id<=0;
        end else if (freeze) begin
            active<=0; valid<=1;
            if (active) sequence_id<=sequence_id+1'b1;
            partial<=partial || pending || |running || sd_busy || arm;
        end else if (active) begin
            for (i=0;i<77;i=i+1) begin
                if (enabled(i)) begin
                    sum={1'b0,count[i]}+{{(WIDTH-1){1'b0}},inc[i]};
                    count[i]<=sum[WIDTH-1:0];
                    overflow[i]<=overflow[i] || sum[WIDTH];
                end
            end
            for (i=0;i<3;i=i+1) begin
                if (running[i]) begin
                    if (&age[i]) clipped[i]<=1;
                    else age[i]<=age[i]+1'b1;
                    if (i!=0 && !(i==1 && censored_read) && !(i==2 && censored_write)) begin
                        if ((&age[i]) || age[i]+1'b1>maximum[i])
                            maximum[i]<=(&age[i]) ? age[i] : age[i]+1'b1;
                    end
                end else age[i]<=0;
            end
            if (!pending) begin tracking<=0; overlap_seen<=0; censored<=0; end
            else begin
                tracking<=1; overlap_seen<=overlap_seen || sd_busy;
                if (|done[2:0]) begin
                    if (latency_done && pi_duration>maximum[0]) maximum[0]<=pi_duration;
                    age[0]<=0; tracking<=0; overlap_seen<=0; censored<=0;
                end
            end
            previous_error<=sd_error; previous_busy<=sd_busy;
            if (sd_start) begin operation<=1; incomplete<=sd_busy || sd_error || sd_stop; end
            if (sd_stop || sd_error) incomplete<=1;
            if (previous_busy && !sd_busy) operation<=0;
        end
    end
    reg censored_read,censored_write;
    always_ff @(posedge clk) begin
        if (reset || (!freeze && arm)) begin
            censored_read<=!reset && running[1]; censored_write<=!reset && running[2];
        end else if (active && !freeze) begin
            if (!running[1]) censored_read<=0;
            if (!running[2]) censored_write<=0;
        end
    end
    generate
        for (genvar n=0;n<77;n=n+1) begin
            assign bank[n*32+:32]={{(32-WIDTH){1'b0}},count[n]};
        end
        for (genvar n=0;n<3;n=n+1) begin
            assign ages[n*32+:32]={{(16-AGE_WIDTH){1'b0}},maximum[n],{(16-AGE_WIDTH){1'b0}},age[n]};
        end
    endgenerate
    always_comb begin
        data=0;
        if (index<77) data={{(32-WIDTH){1'b0}},count[index]};
        else if (index<80) data=ages[(index-77)*32+:32];
        else if (index==80) data=overflow[31:0];
        else if (index==81) data=overflow[63:32];
        else if (index==82) data={19'b0,overflow[76:64]};
        else if (index==83) data={9'b0,clipped,partial,valid,active,1'b0,sequence_id};
        else if (index==84) data=TARGETS;
        else if (index==85) data=32'd100000000;
    end
endmodule
