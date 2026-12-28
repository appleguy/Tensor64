"""Passive first-byte and list-retirement probes for the packed SD recorder."""


def instrument(files):
    """Apply after the packed loss-detecting transform on the original list."""
    port=("    inout [3:0] sd_dat\n);",
          "    output trace_rx,\n    inout [3:0] sd_dat\n);")
    connection=("        .sd_dat(sd_dat)","        .trace_rx(trace_rx),\n        .sd_dat(sd_dat)")
    files["sd/sd_dat.sv"]=[port,("    logic rx_write;",
        "    logic rx_write;\n    assign trace_rx = rx_write;")]
    files["sd/sd_top.sv"]=[port,connection]
    files["top.sv"]=[connection,
        ("wire trace_write, trace_ready;","wire trace_write, trace_ready, trace_rx;"),
        ("        .sd_trace({","        .trace_rx(trace_rx),\n        .sd_trace({")]
    files["n64/n64_top.sv"]=[
        ("    input [3:0] sd_trace,","    input trace_rx,\n    input [3:0] sd_trace,"),
        ("        .sd(sd_trace),","""        .sd(sd_trace),
        .rx_write(trace_rx),
        .list_on(list_status[31]),
        .list_busy(list_status[15]),
        .head_bit(list_status[16]),""")]
    # list_status already contains the registered head. Match that stage on
    # the first accepted byte. A list restart may clear an odd cursor while
    # the device is idle. Qualify each transition with the prior busy bit.
    files["n64/n64_profiler.sv"].extend([
        ("    input [3:0] sd,","""    input [3:0] sd,
    input rx_write, list_on, list_busy, head_bit,"""),
        ("    logic packed_sd;","""    logic packed_sd;
    logic phases, had_rx, first_rx, prior_busy, prior_head;
    wire phase_arm = (wdata[7:0] == 8'hEB) || (wdata[7:0] == 8'hE9);
    wire retired = list_on && prior_busy && (head_bit != prior_head);
    wire phase_event = phases && (first_rx || retired);
    always_ff @(posedge clk) begin
        had_rx <= sd[1] && (had_rx || rx_write);
        first_rx <= rx_write && !had_rx;
        prior_busy <= list_busy;
        prior_head <= head_bit;
    end"""),
        (" || time_due)) begin"," || phase_event || time_due)) begin"),
        ("                sd_last <= sd_now;","""                sd_last <= sd_now;
            end else if (phase_event) begin
                if (ticks[12]) begin
                    mem_wdata <= {3'd5, ticks};
                    value <= {15'd8, retired};
                end else begin
                    mem_wdata <= {3'd7, retired, ticks[11:0]};
                    second <= 1'b0;
                end"""),
        ("        if (packed_sd && on && !full) begin","""        if (packed_sd && on && !full) begin
            // Never move the timestamp of a dropped phase pulse forward.
            if (phase_event && (!take || marker_pending || (sd_last != sd_now)
                    || (first_rx && retired))) lost <= 1'b1;"""),
        ("            packed_sd <= (wdata[7:0] == 8'hCB);",
         """            phases <= phase_arm;
            packed_sd <= phase_arm || (wdata[7:0] == 8'hCB);"""),
        ("            index <= (wdata[7:0] == 8'hCB) ? 13'h0804 : 13'h0800;",
         """            index <= phase_arm ? (wdata[1] ? 13'h0806 : 13'h0808) :
                     (wdata[7:0] == 8'hCB) ? 13'h0804 : 13'h0800;"""),
    ])
    return files
