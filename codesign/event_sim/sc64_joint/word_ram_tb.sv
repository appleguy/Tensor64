// Local memory only. The program below has no external peripherals.
module tb_ram;
    logic clk=0,reset=1,manual=1;
    always #5 clk=!clk;
    // LOCAL_CORE
    logic mi=0,md=0,mw=0;
    logic [31:0] ma,mdata;
    logic [3:0] msel;
    wire ic=manual ? mi : ibus_cycle;
    wire dc=manual ? md : dbus_cycle;
    wire wr=manual ? mw : dbus_write;
    wire [31:0] ia=manual ? ma : ibus_addr;
    wire [31:0] da=manual ? ma : dbus_addr;
    wire [31:0] wd=manual ? mdata : dbus_wdata;
    wire [3:0] be=manual ? msel : dbus_wmask;
    wire iack,dack;
    wire [31:0] ir,dr;
    original_ram gold(clk,ic,dc,wr,ia,da,wd,be,iack,dack,ir,dr);
    candidate_ram trial(clk,ic,dc,wr,ia,da,wd,be,ibus_ack,dbus_ack,ibus_rdata,dbus_rdata);
    logic [31:0] expected [0:511];
    integer stores=0,reads=0,fetches=0,sw=0,sh=0,sb=0,lw=0,cycles=0,reboots=0;
    integer pc=0;

`ifdef CHECK_OTHER_WORD
    integer separate_reads=0;
    always @(posedge clk) if (trial.ram_store) begin
        if (ic || trial.ram_read_index !== (da[10:2] ^ 9'd1))
            $fatal(1,"RAM port collision");
        separate_reads++;
    end
`endif

    task automatic tick;
        @(negedge clk);
    endtask
    task automatic op(input integer idx,input bit write,input logic [3:0] mask,input logic [31:0] v);
        ma=32'h80000000+idx*4;md=1;mw=write;msel=mask;mdata=v;
        tick();
        if (dack!==1 || dbus_ack!==1) $fatal(1,"missing ACK");
`ifdef CHECK_REQUEST_WRITE
        if (write && gold.ram[idx]!==trial.ram[idx])
            $fatal(1,"different memory after request at %d mask=%h",idx,mask);
`endif
        if (!write && (dr!==expected[idx] || dbus_rdata!==expected[idx]))
            $fatal(1,"wrong read at %d mask=%h",idx,mask);
        tick();md=0;
        if (dack!==0 || dbus_ack!==0) $fatal(1,"double ACK");
        if (write) begin
            for (integer b=0;b<4;b++)
                if (mask[b]) expected[idx][8*b +: 8]=v[8*b +: 8];
            stores++;
        end else reads++;
        if (gold.ram[idx]!==expected[idx] || trial.ram[idx]!==expected[idx])
            $fatal(1,"write mismatch %d %h",idx,mask);
    endtask
    task automatic put(input logic [31:0] insn);
        gold.ram[pc]=insn;trial.ram[pc]=insn;
        pc++;
    endtask
    task automatic pair(input logic [2:0] size,input logic [11:0] offset);
        // Store x2 at x1+offset, then read the entire containing word.
        put({offset[11:5],5'd2,5'd1,size,offset[4:0],7'h23});
        put({offset[11:2],2'b00,5'd1,3'b010,5'd3,7'h03});
    endtask
    logic [31:0] last_addr,last_data;
    logic [3:0] last_be;
    logic last_write,last_data_cycle=0;
    always @(posedge clk) if (!manual && !reset) begin
        cycles++;
        if (cycles>90000) $fatal(1,"CPU timeout, pc=%h",ia);
        if (ic && dc) $fatal(1,"concurrent bus requests");
        if (iack!==ibus_ack || dack!==dbus_ack) $fatal(1,"ACK changed");
        if (iack) begin
            if (!ic || ir!==ibus_rdata || ^ir===1'bx) $fatal(1,"instruction data mismatch");
            fetches++;
        end
        if (dc && !dack) begin
            if (last_data_cycle) $fatal(1,"request held without ack");
            last_addr=da;last_data=wd;last_be=be;last_write=wr;last_data_cycle=1;
        end
        if (dack) begin
            if (!dc || !last_data_cycle || {last_addr,last_be,last_write}!=={da,be,wr} ||
                (wr && last_data!==wd)) $fatal(1,"store changed before ACK");
            last_data_cycle=0;
            if (wr) begin
                case (be)
                    15: sw++;
                    3,12: sh++;
                    1,2,4,8: sb++;
                    default: $fatal(1,"illegal byte mask");
                endcase
            end else begin
                if (dr!==dbus_rdata || ^dr===1'bx) $fatal(1,"core read mismatch");
                lw++;
            end
        end
    end
    initial begin
        repeat(4) tick();
        for (integer i=0;i<512;i++) begin
            expected[i]=32'h1219fe33 ^ (i*32'h0903e17b);
            gold.ram[i]=expected[i];trial.ram[i]=expected[i];
        end
        for (integer i=0;i<512;i++) for (integer k=0;k<16;k++) begin
            op(i,1,k[3:0],32'h5a260008^(i*32'h01070905)^(k*32'hc3b71189));
            op(i,0,4'hf,0);
        end
        // Each group exercises all byte lanes, halfwords and complete words.
        // No memory-mapped I/O. Instructions 0..451, data 480..511.
        put(32'h800000b7); // LUI x1, 0x80000
        put(32'h6a955137); // LUI x2, 0x6a955
        put(32'h67b10113); // ADDI x2, x2, 0x67b
        for (integer i=480;i<512;i++) begin
            pair(2,4*i);
            for (integer j=0;j<4;j++) pair(0,4*i+j);
            pair(1,4*i);pair(1,4*i+2);
        end
        put(32'h0000006f); // JAL x0,0
        if (pc>480) $fatal(1,"overlapping diagnostic");
        repeat(3) tick();manual=0;reset=0;
        while (lw<224) tick();
        repeat(12) tick();
        for (integer i=0;i<512;i++)
            if (gold.ram[i]!==trial.ram[i]) $fatal(1,"word mismatch after program");
        reset=1;repeat(6) tick();reset=0;
        while (!(ic && ibus_ack && ia==32'h80000000)) tick();
        if (ibus_rdata!==32'h800000b7) $fatal(1,"restart changed fetch");
        reboots++;
        $display("RAM,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                 512,16,stores,reads,fetches,sw,sh,sb,lw,cycles,reboots);
`ifdef CHECK_OTHER_WORD
        $display("SEPARATE,%0d",separate_reads);
`endif
        $display("WORD_OK");
        $finish;
    end
endmodule
