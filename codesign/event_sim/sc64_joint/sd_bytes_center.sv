// Isolated sizing core. One tag, then 4 x (2/1 or 4/3) bits LSB first.
// q6 selects high-plane bytes, q4 produces two GGUF bytes. Set mode
// before the first input byte and hold through the last group. External
// framing must account for literals, count groups and flush padding.
module sd_bytes_center (
    input wire clk, reset, q6,
    input wire [7:0] data_in,
    input wire in_valid,
    output wire in_ready,
    output wire out_valid,
    input wire out_ready,
    output wire [15:0] data_out
);
    reg [23:0] buf_bits;
    reg [4:0] count;
    wire narrow = buf_bits[0];
    wire [4:0] width = q6 ? (narrow ? 5 : 9) : (narrow ? 13 : 17);
    assign in_ready = (count <= 16);
    assign out_valid = (count >= width);
    wire pop = out_valid && out_ready;
    wire push = in_valid && in_ready;
    wire [23:0] combined = push ? (buf_bits | ({16'b0,data_in} << count)) : buf_bits;
    wire [15:0] dense;
    wire [7:0] high;
    for (genvar i=0; i<4; i=i+1) begin
        assign dense[4*i+:4] = {~buf_bits[3*i+3],buf_bits[3*i+1+:3]};
        assign high[2*i+:2] = {~buf_bits[i+1],buf_bits[i+1]};
    end
    assign data_out = narrow ? (q6 ? {8'd0,high} : dense)
                             : (q6 ? {8'd0,buf_bits[8:1]} : buf_bits[16:1]);
    always @(posedge clk) begin
        if (reset) begin
            buf_bits <= 0;
            count <= 0;
        end else begin
            buf_bits <= pop ? (combined >> width) : combined;
            count <= count + (push ? 5'd8 : 5'd0) - (pop ? width : 5'd0);
        end
    end
endmodule
