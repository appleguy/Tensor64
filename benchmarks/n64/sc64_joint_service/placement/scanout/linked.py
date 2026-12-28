# Appended by emit.py to the existing immutable placement verifier.
def address(symbol):
    hit = re.search(rf"^([0-9a-f]+) [0-9a-f]+ \w {symbol}$", symbols, re.M)
    assert hit, symbol
    return int(hit[1], 16)


def index(addr):
    return (addr & 8191) // 16


boot = address("__boot_consoletype")
stamps = address("stamp_block") + stamp_pad
ids = [i for i in range(256) if index(stamps + i*44 + 8) == index(boot)]
print(json.dumps({"boot": hex(boot), "stamps": hex(stamps), "aliases": ids, "index": index(boot),
                  "scan_vblank": hex(address("scan_vblank")), "pi_train":hex(address("pi_train"))}))
assert ids == [88], "the linked cache discriminator moved"
assert 88 * 16384 + 0x58000 == 0x1b8000
assert ((88 * 16384) ^ 0x200000) + 0x58000 == 0x3b8000
assert "scan_vblank" in listing and "unregister_VI_handler" in listing
assert "debug_init_sdfs" not in symbols
assert "SCAN,MOCK,switch=ok,refresh=ok,restore=ok,late=ok" in Path("host.log").read_text()
gp = int(re.search(r"^([0-9a-f]+) \w _gp$", symbols, re.M)[1], 16)
poll = re.search(r"^([0-9a-f]+):\s+\w+\s+lw\s+v0,(-?\d+)\(t0\)\n"
                 r"([0-9a-f]+):\s+\w+\s+lw\s+s6,(-?\d+)\(gp\)", train, re.M)
assert poll and int(poll[2]) == stamp_pad + 8 and gp + int(poll[4]) == boot
assert int(poll[3], 16) == int(poll[1], 16) + 4
print(json.dumps({"launch_hi_read": poll[1], "boot_read": poll[3],
                  "word": hex(stamps + ids[0] * 44 + 8)}))
