"""In-memory Verilator filter for the Image C SD collector and SDRAM controller.

No synthesis inputs. The unselected branches retain the Image C behavior. A
different bank can only help when the controller preserves its open row.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The stock eight-halfword group is unchanged unless +GROUP32 is set.
# A 512-byte descriptor is an integral multiple of either group. The collector
# still accepts at most 16 halfwords. The existing DMA busy and cancellation
# paths must use the new group threshold too.
def _collector(code, change):
    code = change(code, "    logic sel, collect_ack;", """    logic sel, collect_ack;
    bit group32;
    initial group32 = $test$plusargs("GROUP32");
    wire group_ready;""")
    for original, replacement in (
        ("sel && (fill[4] || fill[3]) && !burst_take", "sel && group_ready && !burst_take"),
        ("!burst_take && !(fill[4] || fill[3])", "!burst_take && !group_ready"),
        ("    assign pending = sel", """    assign group_ready = fill[4] || (!group32 && fill[3]);
    assign pending = sel"""),
    ):
        code = change(code, original, replacement)
    return code


def _controller(code, change):
    # Hold a row per bank, but retain the single, non-preemptible data bus.
    # On a PI bank conflict keep the existing safe PRE-all sequence. On an SD
    # bank conflict PRE only that bank before its visit. No overlaps across
    # the command bus and no changes to PI FIFO or refresh priority.
    code = change(code, "    logic [3:0] burst_step;", """    logic [4:0] burst_step;
    bit group32, park;
    initial begin
        group32 = $test$plusargs("GROUP32");
        park = $test$plusargs("PARK");
    end
    logic [3:0] row_valid;
    logic [12:0] tag [0:3];
    wire [1:0] read_bank = mem_bus.address[25:24];
    wire [1:0] write_bank = burst_address[25:24];
    wire normal_hit = row_valid[read_bank] && (tag[read_bank] == mem_bus.address[23:11]);
    wire burst_hit = row_valid[write_bank] && (tag[write_bank] == burst_address[23:11]);
    wire single_pre = park && state == S_ACTIVE && next_state == S_BURST;
    always_ff @(posedge clk) begin
        if (reset) row_valid <= 4'd0;
        else if (sdram_next_cmd == CMD_ACT) begin
            row_valid[in_burst ? write_bank : read_bank] <= 1'b1;
            tag[in_burst ? write_bank : read_bank] <= in_burst ? burst_address[23:11] : mem_bus.address[23:11];
        end else if (sdram_next_cmd == CMD_PRE) begin
            if (single_pre) row_valid[write_bank] <= 1'b0;
            else row_valid <= 4'd0;
        end
    end""")
    for before, after in (
        ("burst_step <= 4'd10", "burst_step <= (group32 ? 5'd18 : 5'd10)"),
        ("if (burst_step == 4'd1) sdram_next_cmd = CMD_ACT;",
         "if (burst_step == 4'd1 && !(park && burst_hit)) sdram_next_cmd = CMD_ACT;"),
        ("if (request_in_current_active_bank_row) begin",
         "if (park ? normal_hit : request_in_current_active_bank_row) begin"),
        ("if (burst_step == 4'd12) begin", """if (park && burst_step == (group32 ? 5'd20 : 5'd12)) begin
                    next_state = S_ACTIVE;
                end else if (burst_step == (group32 ? 5'd20 : 5'd12)) begin"""),
        ("2'b00,          // [BA1:BA0] Don't care", "single_pre ? write_bank : 2'b00,"),
        ("1'b1,           // [A10] Precharge all banks", "!single_pre,"),
        ("                    end else if (precharge_valid) begin", """                    end else if (park && !row_valid[read_bank] && precharge_valid) begin
                        next_state = S_ACTIVATING;
                        sdram_next_cmd = CMD_ACT;
                    end else if (precharge_valid) begin"""),
        ("next_state = S_BURST;\n                    sdram_next_cmd = CMD_PRE;",
         """next_state = S_BURST;
                    if (!park || (row_valid[write_bank] && !burst_hit)) sdram_next_cmd = CMD_PRE;"""),
    ):
        code = change(code, before, after)
    return code


def instrument(name, body, change):
    if name not in {"sd_top.sv", "memory_sdram.sv", "tb_chip.sv"}:
        return body
    code = body.decode().replace("\r\n", "\n")
    if name == "sd_top.sv":
        code = _collector(code, change)
    elif name == "memory_sdram.sv":
        code = _controller(code, change)
    else:
        monitor = (HERE / "row_stats.svh").read_text()
        code = change(code, "task mixed_suite(input string file_name);",
                      monitor + "\ntask mixed_suite(input string file_name);")
        code = change(code, "parallel_head = !$test$plusargs(\"SERIAL\");",
                      """row_cart = $test$plusargs("SAMEBANK") ? 'h00800000 : GW_CART;
    if ($test$plusargs("PLUS512")) row_cart += 512;
    parallel_head = !$test$plusargs("SERIAL");""")
        code = change(code, "job(i, GW_CART+(i/11)*MX_STRIDE", "job(i, row_cart+(i/11)*MX_STRIDE")
        code = change(code, "ram8(GW_CART+w*MX_STRIDE+i)", "ram8(row_cart+w*MX_STRIDE+i)")
        code = change(code, "    finished = cyc;\n    rt_active = 0;",
                      "    finished = cyc;\n    row_report();\n    rt_active = 0;")
    return code.encode()
