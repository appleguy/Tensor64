# Preserve the full-packet hot data addresses inside the retry fixture's BSS.
# Input is the ordinary fixed-PI-slot copy of the SDK's linker script.
/^[[:space:]]*\*\(\.bss\*\)[[:space:]]*$/ {
    print "        *(.bss.bands.* .bss.plans.* .bss.checkpoints.*)"
    print "        . = ABSOLUTE(0x800a2678);"
    print "        *(.bss.pipe_logits)"
    print "        . = ABSOLUTE(0x800c1a80);"
    print "        *(.bss.widened .bss.active_scale .bss.original .bss.sums)"
    print "        . = ABSOLUTE(0x800c2de0);"
    print "        *(.bss.retries.*)"
    print "        . = ABSOLUTE(0x800c5340);"
    found++
}
{ print }
END { if (found != 1) exit 1 }
