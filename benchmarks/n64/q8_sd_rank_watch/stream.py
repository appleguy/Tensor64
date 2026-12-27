"""Apply the accepted whole-queue recorder to the immutable rank guest."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REV = "d0484e574"
RANK = "benchmarks/n64/q8_sd_rank/stream.py"


def git_blob(rev, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{rev}:{path}"], cwd=HERE, text=True
    )


rank = {"__name__": "accepted_rank", "__file__": str(HERE / "stream.py")}
exec(compile(git_blob(REV, RANK), RANK, "exec"), rank)
edit = rank["edit"]
rank["ARMS"] += [name.rstrip("0123456789") + str(i + 10) for i, name in enumerate(rank["ARMS"])]
rank["MASKS"] *= 2
base = rank["base"]
prefix = rank["prefix"]
rank_overlay = prefix["overlay"]
RECORD = "0101010101/1010101010"


def host(text):
    text = edit(text, "unsigned treatment = arm < 5 ? arm : 9 - arm;",
                """unsigned position = arm % 10;
        unsigned treatment = position < 5 ? position : 9 - position;
        assert(rank_watch_record(arm) == ((arm % 2) != (arm >= 10)));""")
    text = edit(text, "    puts(\"SDOV,HOST_HANDOFF,", """    for (unsigned block = 0; block < 2; ++block)
        for (unsigned position = 0; position < 5; ++position) {
            unsigned first = block * 10 + position, second = block * 10 + 9 - position;
            assert(rank_masks[first] == rank_masks[second]);
            assert(rank_watch_record(first) != rank_watch_record(second));
        }
    puts("SDOV,HOST_HANDOFF,""")
    return edit(text, "arms=10,terminals=48/46/46/46/44/44/46/46/46/48",
                "arms=20,terminals=48/46/46/46/44/44/46/46/46/48/48/46/46/46/44/44/46/46/46/48")


def overlay(name, text):
    text = rank_overlay(name, text)
    if name == "q8_sd_overlap.c":
        text = edit(text, "early_jobs=8/8/8/8/8/8/8/8/8/8,", "early_jobs=" + "/".join(["8"] * 20) + ",")
        text = edit(text, "tail_jobs=4,poll_us=50,recorder=off", f"tail_jobs=4,poll_us=50,recorder={RECORD}")
        start = text.index('    debugf("SDOV,RANK_PLAN,used=')
        end = text.index("\n", start)
        text = text[:end] + (
            f'\n    debugf("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record={RECORD}\\n");'
        ) + text[end:]
        text = edit(text, '''    debugf("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=111111\\n");
    debugf("SDOV,CHAIN_PARTITION_PLAN,variants=hybrid/compact/aligned,parts=102+8x256+230+68/144+9x256/204+8x255+204\\n");''',
                    '    /* The rank watch plan is emitted after RANK_PLAN. */')
        text = edit(text, '"q8_sd_rank"', '"q8_sd_rank_watch"')
        return edit(text, "static unsigned rank_mask;", """static bool rank_watch_record(unsigned arm)
{
    return (arm & 1u) != (arm >= 10);
}

static unsigned rank_mask;""")
    if name == "q8_sd_engine.inc":
        return edit(text, "engine_words[2 * ENGINE_EVENTS];",
                    'engine_words[2 * ENGINE_EVENTS] __attribute__((section(".bss.rank_watch")));')
    if name == "q8_sd_chain.inc":
        text = edit(text, """#if defined(SDOV_CHAIN_PARTITION) && defined(SDOV_CHAIN_WATCH)
                                true,""", """#if defined(SDOV_CHAIN_PARTITION) && defined(SDOV_CHAIN_WATCH)
                                rank_watch_record(i),""")
        return edit(text, "ok && d.opened && engine_mark(&w->mark[1], CLOSE_TAG)",
                    "ok && d.opened && !(*PI_STATUS & 7u) && engine_mark(&w->mark[1], CLOSE_TAG)")
    return text


prefix["overlay"] = overlay
rank_host = rank["host"]
rank["host"] = lambda text: host(rank_host(text))


def makefile():
    text = base["makefile"]().replace("q8_sd_handoff", "q8_sd_rank_watch")
    text = text.replace("T64 Q8 SD Handoff", "T64 Q8 Rank Watch").replace("sdhandoff27", "sdrankwatch27")
    return edit(text, "-DSDOV_CHAIN_RESIDENT", "-DSDOV_CHAIN_RESIDENT -DSDOV_WATCH -DSDOV_CHAIN_WATCH")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        script = edit(git_blob("c3070ee07", "benchmarks/n64/q8_sd_handoff/build.sh"),
                      "q8_sd_handoff.z64", "q8_sd_rank_watch.z64")
        subprocess.run(["bash", "-c", script, "rank-watch", *sys.argv[2:]], cwd=HERE, check=True)
    elif cmd == "makefile":
        print(makefile(), end="")
    elif cmd == "early-period":
        sys.stdout.buffer.write(base["window"]["fixture"]())
    elif cmd == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        ns = {"__name__": "accepted_payload"}
        exec(prefix["source"]("q8_pi_capture/payload.py"), ns)
        payload = bytes(ns["payload"]())
        assert rom[0x60000:0x60000 + len(payload)] == payload
        assert rom[0x80000:0x6e0000] == base["window"]["fixture"]()
        assert all(tag in rom for tag in (b"sdrankwatch27", b"T64STATUS1", b"T64WORK1"))
        print("Accepted payloads and rank-watch status verified")
    else:
        sys.stdout.write(prefix["source"](cmd))
