"""Two explicit 512 x 18 EBRs for the 512 x 32 local CPU memory.

The route worker formats the existing local memory initialization in place
on the synthesis host. The pin bench uses fabricated data only. No program
words or vendor models are returned by the worker.
"""


def init_fields(words, bank):
    """Build the PDPW8KC parameter list for one halfword of each word."""
    if bank not in (0, 1) or not 0 < len(words) <= 512 or any(w < 0 or w >= 2**32 for w in words):
        raise ValueError("expected 1..512 unsigned 32-bit words and a halfword index")
    fields = [0] * 32
    for address, value in enumerate(words):
        half = (value >> (16 * bank)) & 0xffff
        cells = (half & 0xff) | ((half & 0xff00) << 1)
        fields[address // 16] |= cells << (20 * (address % 16))
    return "".join(f',\n        .INITVAL_{i:02X}("0x{value:080X}")' for i, value in enumerate(fields))


def native_init(plan, path):
    """Called only in the pinned native working directory before PAR."""
    import re
    text = path.read_text().splitlines()
    if not text or any(not re.fullmatch("[a-fA-F0-9]{8}", row) for row in text):
        raise ValueError("unexpected initialization word")
    words = [int(row, 16) for row in text]
    pairs = plan["n64/n64_cic.sv"][1]
    for bank in (0, 1):
        key = f"/* LOCAL_INIT_{bank} */"
        index, = [i for i, (_, value) in enumerate(pairs) if key in value]
        source, value = pairs[index]
        if value.count(key) != 1:
            raise ValueError("ambiguous memory parameter list")
        pairs[index] = (source, value.replace(key, init_fields(words, bank)))


def primitive(bank):
    """PDPW8KC read lanes are swapped relative to the 18-bit write input."""
    ports = ["CLKW(clk)", "CEW(ram_store)", "CLKR(clk)", "CER(1'b1)", "OCER(1'b1)", "RST(1'b0)"]
    ports += [f"CS{side}{i}(1'b0)" for side in "WR" for i in range(3)]
    ports += [f"BE{i}(dbus_wmask[{2*bank+i}])" for i in range(2)]
    ports += [f"ADW{i}(dbus_addr[{2+i}])" for i in range(9)]
    ports += [f"ADR{i}(1'b0)" for i in range(4)]
    ports += [f"ADR{i+4}(ram_read_index[{i}])" for i in range(9)]
    for i in range(18):
        byte, bit = divmod(i, 9)
        data = 16*bank + 8*byte + bit
        pin = "1'b0" if bit == 8 else f"dbus_wdata[{data}]"
        out = "" if bit == 8 else f"ram_output[{data}]"
        ports.extend((f"DI{i}({pin})", f"DO{(i+9)%18}({out})"))
    wires = ",\n        .".join(ports)
    return f"""    PDPW8KC #(.DATA_WIDTH_W(18), .DATA_WIDTH_R(18), .GSR("DISABLED")/* LOCAL_INIT_{bank} */)
    ram_pair_{bank} (
        .{wires}
    );"""


def pair_body():
    return """    wire ram_store = dbus_cycle && dbus_write && dbus_addr[31:30] == 2'b10;
    wire [8:0] ram_read_index = ram_addr ^ {8'd0, ram_store};
    always_ff @(posedge clk) ibus_ack <= ibus_cycle && !ibus_ack;
""" + "\n".join(primitive(k) for k in (0, 1))


def edits(original):
    (read, _), remove = original
    memory = pair_body()
    init = """    initial begin
        $readmemh("../../../sw/cic/build/cic.mem", ram);
    end"""
    return [("    logic [31:0] ram [0:511];\n", ""), (read, memory), remove, (init, "")]


def model():
    """Minimal synchronous functional model for this exact pair of 18-bit ports."""
    widths = dict(CSW=3, CSR=3, BE=2, ADW=9, ADR=13, DI=18, DO=18)
    ports = ["input wire CLKW, CEW, CLKR, CER, OCER, RST"]
    for name, width in widths.items():
        kind = "output wire" if name == "DO" else "input wire"
        ports.append(kind+" "+", ".join(f"{name}{i}" for i in range(width)))
    line = ",\n    ".join(ports)

    def pins(name):
        return "{"+", ".join(f"{name}{i}" for i in reversed(range(widths[name])))+"}"

    return f"""
module PDPW8KC #(parameter DATA_WIDTH_W=18, DATA_WIDTH_R=18, GSR="DISABLED") (
    {line}
);
    wire [17:0] di = {pins('DI')};
    wire [8:0] wa = {pins('ADW')};
    wire [12:0] ra = {pins('ADR')};
    logic [17:0] mem [0:511];
    logic [17:0] q;
    always @(posedge CLKW) if (CEW && {pins('CSW')}==0) begin
        if (CER && wa == ra[12:4]) $fatal(1, "local RAM address collision");
        if (BE0) mem[wa][8:0] <= di[8:0];
        if (BE1) mem[wa][17:9] <= di[17:9];
    end
    always @(posedge CLKR) if (CER && {pins('CSR')}==0)
        q <= mem[ra[12:4]];
    assign {pins('DO')} = {{q[8:0], q[17:9]}};
endmodule
"""


def reference_lines(lines):
    """Only the inferred-memory control has a simulation-only readmem call."""
    warning = "%Warning: ../../../sw/cic/build/cic.mem:0: $readmem file not found"
    if not lines or lines[0] != warning or lines.count(warning) != 1:
        raise ValueError("expected exactly one original initialization warning")
    return lines[1:]


def fixture(bench):
    """Expose logical RAM to the existing test's preload and independent checker."""
    import re
    def view(index):
        return "{"+", ".join(f"trial.ram_pair_{bank}.mem[{index}][{hi}:{lo}]"
                             for bank in (1, 0) for hi, lo in ((16, 9), (7, 0)))+"}"
    return re.sub(r"trial\.ram\[(\w+)\]", lambda m: view(m[1]), bench)
