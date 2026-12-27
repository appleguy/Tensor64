# Keep the original MIPS SDK helper addresses after the shorter schedule setup.
# 0x11260 is the .8 offset of sc64aux_vi_blank from .text at 0x80064000.
$0 ~ /^[[:space:]]*\*\(\.text\.\*\)[[:space:]]*$/ {
    print "        *q8_packet_fixed.o(.text.*)"
    print "        . = 0x11260;"
}
{ print }
