// SPDX-License-Identifier: GPL-3.0-or-later
// Port of the official Verilator test path onto upstream a1e7996.
// SDRAM and FIFO mocks are reused verbatim from b37d687 (see prepare.sh).
module path_core #(parameter OBSERVE=0) (
    input clk, reset, arm, freeze,
    input aleh, alel, rd, wr,
    input [15:0] ad_in,
    input sd_start, usb_start, stop_dma, direction, swap_bytes,
    input [26:0] dma_address, dma_length,
    input sd_fill, usb_fill,
    input cfg_request, cfg_write,
    input [26:0] cfg_address,
    input [6:0] index,
    output [1023:0] trace_bus,
    output [11:0] raw, owned, done,
    output [5:0] bytes_done,
    output [2:0] pending,
    output [31:0] flags,
    output [2463:0] bank,
    output [95:0] ages,
    output [76:0] overflow,
    output [2:0] clipped,
    output active, valid, partial,
    output [15:0] sequence_id,
    output [31:0] data,
    output [15:0] pi_data,
    output pi_oe,
    output fifo_flush, fifo_push, fifo_pop, pi_take,
    output [15:0] fifo_word, fifo_head
);
    n64_scb scb();
    n64_reg_bus regs();
    mem_bus n64(); mem_bus cfg(); mem_bus usb(); mem_bus sd();
    mem_bus dram(); mem_bus flash(); mem_bus bram();
    dma_scb sd_ctl(); dma_scb usb_ctl();
    fifo_bus sd_fifo(); fifo_bus usb_fifo();
    wire [15:0] ad;
    assign ad = (aleh || alel || rd) ? ad_in : 16'hzzzz;
    assign regs.flashram_rdata=16'hcafe;
    assign regs.dd_rdata=16'hcafe;
    assign regs.cfg_rdata=16'hcafe;
    assign scb.bootloader_enabled=0;
    assign scb.rom_write_enabled=1;
    assign scb.rom_shadow_enabled=0;
    assign scb.rom_extended_enabled=0;
    assign scb.sram_enabled=0;
    assign scb.sram_banked=0;
    assign scb.flashram_enabled=0;
    assign scb.dd_enabled=0;
    assign scb.ddipl_enabled=0;
    assign scb.flashram_read_mode=0;
    assign scb.cfg_unlock=0;
    assign cfg.request=cfg_request;
    assign cfg.write=cfg_write;
    assign cfg.wmask=3;
    assign cfg.address=cfg_address;
    assign cfg.wdata=16'h4321;
    n64_pi pi(.clk(clk),.reset(reset),.mem_bus(n64),.reg_bus(regs),.n64_scb(scb),
        .n64_reset(!reset),.n64_nmi(1'b1),.n64_pi_alel(alel),.n64_pi_aleh(aleh),
        .n64_pi_read(rd),.n64_pi_write(wr),.n64_pi_ad(ad));
    memory_arbiter arb(.clk(clk),.reset(reset),.n64_scb(scb),.n64_bus(n64),
        .cfg_bus(cfg),.usb_dma_bus(usb),.sd_dma_bus(sd),
        .sdram_mem_bus(dram),.flash_mem_bus(flash),.bram_mem_bus(bram));
    memory_dma sd_dma(.clk(clk),.reset(reset),.dma_scb(sd_ctl),.fifo_bus(sd_fifo),.mem_bus(sd));
    memory_dma usb_dma(.clk(clk),.reset(reset),.dma_scb(usb_ctl),.fifo_bus(usb_fifo),.mem_bus(usb));
    dma_controller_mock sdc(.clk(clk),.reset(reset),.dma_scb(sd_ctl),.start(sd_start),
        .stop(stop_dma),.direction(direction),.byte_swap(swap_bytes),
        .starting_address(dma_address),.transfer_length(dma_length));
    dma_controller_mock usbc(.clk(clk),.reset(reset),.dma_scb(usb_ctl),.start(usb_start),
        .stop(stop_dma),.direction(direction),.byte_swap(swap_bytes),
        .starting_address(dma_address),.transfer_length(dma_length));
    fifo_bus_fifo_mock #(.DEPTH(1024),.FILL_RATE(3),.DRAIN_RATE(3)) sdf(
        .clk(clk),.reset(reset),.fifo_bus(sd_fifo),.flush(1'b0),
        .rx_fill_enabled(sd_fill),.tx_drain_enabled(1'b1));
    fifo_bus_fifo_mock #(.DEPTH(1024),.FILL_RATE(4),.DRAIN_RATE(4)) usbf(
        .clk(clk),.reset(reset),.fifo_bus(usb_fifo),.flush(1'b0),
        .rx_fill_enabled(usb_fill),.tx_drain_enabled(1'b1));
    memory_sdram_mock sdram(.clk(clk),.reset(reset),.mem_bus(dram));
    target_mock fm(.clk(clk),.reset(reset),.bus(flash));
    target_mock bm(.clk(clk),.reset(reset),.bus(bram));
    wire [2:0] request={bram.request,flash.request,dram.request};
    wire [2:0] ack={bram.ack,flash.ack,dram.ack};
    wire [5:0] owner={arb.bram_source_request,arb.flash_source_request,arb.sdram_source_request};
    wire [2:0] write_bus={bram.write,flash.write,dram.write};
    wire [5:0] masks={bram.wmask,flash.wmask,dram.wmask};
    wire [3:0] rq={sd.request,usb.request,cfg.request,n64.request};
    wire [26:0] addr[0:3];
    assign addr[0]=n64.address; assign addr[1]=cfg.address;
    assign addr[2]=usb.address; assign addr[3]=sd.address;
    for(genvar r=0;r<4;r=r+1) begin
        for(genvar t=0;t<3;t=t+1) begin
            wire decoded=t==0 ? !addr[r][26] :
                t==1 ? addr[r][26:24]==4 : addr[r][26:24]>=5;
            assign raw[r*3+t]=rq[r] && decoded;
            assign owned[r*3+t]=request[t] && owner[t*2+:2]==r;
            assign done[r*3+t]=owned[r*3+t] && ack[t];
        end
    end
    for(genvar t=0;t<3;t=t+1) begin
        assign bytes_done[t*2+:2]=done[9+t] && write_bus[t] ?
            {1'b0,masks[t*2]}+{1'b0,masks[t*2+1]} : 2'b0;
        assign pending[t]=raw[t] && !n64.write;
    end
    wire pi_busy=scb.pi_sdram_active || scb.pi_flash_active || (pi.pi_mode==0 && pi.read_port==1);
    wire sd_busy=sd_ctl.busy && sd_ctl.direction;
    wire re=pi.read_port==1 && pi.read_op && pi.read_fifo_empty;
    wire wf=pi.write_port==1 && pi.write_op && pi.write_fifo_full;
    // flags are pre-edge observation taps, not counter increment commands.
    assign flags={12'b0,sd_ctl.stop,sd_ctl.start && sd_ctl.direction,
        4'b0, // SD DAT flags are not modelled by the FIFO mock (unit-tested separately).
        sdram.memory_sdram_inst.state==6,sdram.memory_sdram_inst.state==3,
        sdram.memory_sdram_inst.state==7,
        wf && pi.write_fifo_wait,wf,pi.write_fifo_wait,
        re && pi.read_fifo_wait,re,pi.read_fifo_wait,
        scb.pi_flash_active,scb.pi_sdram_active,sd_busy,pi_busy};
    assign pi_data=pi.n64_pi_ad_out;
    assign pi_oe=pi.n64_pi_ad_oe;
    assign fifo_flush=reset || !pi.pi_reset || pi.alel_op;
    assign fifo_push=pi.read_fifo_write;
    assign fifo_pop=pi.read_fifo_read;
    assign fifo_word=pi.read_fifo_wdata;
    assign fifo_head=pi.read_fifo_rdata;
    assign pi_take=pi.read_port==1 && !pi.read_fifo_empty && (pi.read_op || pi.read_fifo_wait);
    // Every interface output of arbiter, SDRAM controller and PI, even when idle.
    assign trace_bus={
        n64.request,n64.write,n64.wmask,n64.address,n64.wdata,n64.ack,n64.rdata,
        cfg.ack,cfg.rdata,usb.ack,usb.rdata,sd.ack,sd.rdata,
        dram.request,dram.write,dram.wmask,dram.address,dram.wdata,dram.ack,dram.rdata,
        flash.request,flash.write,flash.wmask,flash.address,flash.wdata,
        bram.request,bram.write,bram.wmask,bram.address,bram.wdata,
        sdram.sdram_cs,sdram.sdram_ras,sdram.sdram_cas,sdram.sdram_we,
        sdram.sdram_ba,sdram.sdram_a,sdram.sdram_dqm,sdram.sdram_dq,
        sdram.memory_sdram_inst.sdram_dq_output_enable,
        sdram.memory_sdram_inst.sdram_dq_output,
        pi.n64_pi_ad_oe,pi.n64_pi_ad_out,ad,
        regs.flashram_select,regs.dd_select,regs.cfg_select,
        regs.read,regs.write,regs.address,regs.wdata,
        scb.n64_reset,scb.n64_nmi,scb.sram_done,scb.pi_sdram_active,scb.pi_flash_active,
        scb.pi_debug_address,scb.pi_debug_rw_count,scb.pi_debug_direction,scb.pi_debug_fifo_flags,
        sd_ctl.busy,usb_ctl.busy};
    if(OBSERVE) begin
        sc64_observe #(.TARGETS(7)) obs(.clk(clk),.reset(reset),.arm(arm),.freeze(freeze),
            .raw(raw),.owned(owned),.done(done),.sd_bytes(bytes_done),.pi_pending(pending),
            .pi_busy(flags[0]),.sd_busy(flags[1]),.pi_sdram(flags[2]),.pi_flash(flags[3]),
            .read_wait(flags[4]),.read_empty(flags[5]),.read_repeat(flags[6]),
            .write_wait(flags[7]),.write_full(flags[8]),.write_repeat(flags[9]),
            .service(flags[12:10]),.sd_full(flags[13]),.sd_overflow(flags[14]),
            .sd_clock_stop(flags[15]),.sd_error(flags[16]),.sd_start(flags[17]),.sd_stop(flags[18]),
            .index(index),.data(data),.active(active),.valid(valid),.sequence_id(sequence_id),
            .overflow(overflow),.clipped(clipped),.partial(partial),.bank(bank),.ages(ages));
    end else begin
        assign bank=0; assign ages=0; assign overflow=0; assign clipped=0;
        assign partial=0; assign sequence_id=0; assign active=0; assign valid=0; assign data=0;
    end
endmodule

// Sibling instances avoid recursive specialization of the simulation top.
module observed_path (
    input clk, reset, arm, freeze,
    input aleh, alel, rd, wr,
    input [15:0] ad_in,
    input sd_start, usb_start, stop_dma, direction, swap_bytes,
    input [26:0] dma_address, dma_length,
    input sd_fill, usb_fill,
    input cfg_request, cfg_write,
    input [26:0] cfg_address,
    input [6:0] index,
    output [1023:0] trace_bus, baseline_trace, trace_diff,
    output [11:0] raw, owned, done,
    output [5:0] bytes_done,
    output [2:0] pending,
    output [31:0] flags,
    output [2463:0] bank,
    output [95:0] ages,
    output [76:0] overflow,
    output [2:0] clipped,
    output active, valid, partial,
    output [15:0] sequence_id,
    output [31:0] data,
    output [15:0] pi_data,
    output pi_oe, trace_equal,
    output fifo_flush, fifo_push, fifo_pop, pi_take,
    output [15:0] fifo_word, fifo_head
);
    path_core #(.OBSERVE(1)) candidate(.*);
    path_core #(.OBSERVE(0)) baseline(.*,.trace_bus(baseline_trace),
        .raw(),.owned(),.done(),.bytes_done(),.pending(),.flags(),.bank(),.ages(),
        .overflow(),.clipped(),.active(),.valid(),.partial(),.sequence_id(),.data(),
        .pi_data(),.pi_oe(),.fifo_flush(),.fifo_push(),.fifo_pop(),.pi_take(),
        .fifo_word(),.fifo_head());
    assign trace_diff=trace_bus ^ baseline_trace;
    assign trace_equal=trace_bus==baseline_trace;
endmodule

module target_mock(input clk,reset,mem_bus.memory bus);
    reg [3:0] wait_count;
    always_ff @(posedge clk) begin
        bus.ack<=0;
        if(reset) wait_count<=0;
        else if(bus.request && !bus.ack) begin
            if(wait_count==5) begin
                bus.ack<=1; wait_count<=0; bus.rdata<=bus.address[15:0]^16'hacdc;
            end else wait_count<=wait_count+1'b1;
        end
    end
endmodule
