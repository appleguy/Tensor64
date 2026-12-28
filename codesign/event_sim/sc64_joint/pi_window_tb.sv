module tb_windows;
    logic clk=0,reset=1,pi_reset=0,end_op=0,aleh_op=0;
    logic [15:0] high=0;
    logic [11:0] cfg=0;
    wire [41:0] a,b;
    integer hits=0,checks=0,sticky=0;
    before_pi ref_pi(clk,reset,pi_reset,end_op,aleh_op,high,cfg,a);
    after_pi new_pi(clk,reset,pi_reset,end_op,aleh_op,high,cfg,b);
    task automatic sample;
        #1 clk=1;#1 clk=0;
        if (a!==b || ^a[1:0]===1'bx) $fatal(1,"mismatch %h %h %h %h",high,cfg,a,b);
    endtask
    initial begin
        sample();reset=0;pi_reset=1;
        for (integer c=0;c<16;c++) begin
            for (integer i=0;i<65536;i++) begin
                high=i[15:0];cfg={i[7:0]^i[15:8],c[3:0]};
                // Clear prior state on the same edge as a new decode.
                end_op=1;aleh_op=1;sample();
                if (^a===1'bx) $fatal(1,"unexpected X at decode");
                checks++;
                if (a[0]) begin
                    hits++;
                    // Other windows cannot release a latched reservation.
                    end_op=0;aleh_op=0;cfg=0;high=0;sample();
                    if (!b[0]) $fatal(1,"lost on idle");
                    aleh_op=1;sample();
                    if (!b[0]) $fatal(1,"lost on relatch");
                    sticky++;
                    case (i%3)
                        0: begin reset=1;sample();reset=0;end
                        1: begin aleh_op=0;pi_reset=0;sample();pi_reset=1;end
                        2: begin aleh_op=0;end_op=1;sample();end
                    endcase
                    if (b[0]) $fatal(1,"stuck reservation");
                end
            end
        end
        $display("WINDOW,%0d,%0d,%0d,%0d,%0d",65536,16,checks,sticky,hits);
        $display("WINDOW_OK");
        $finish;
    end
endmodule
