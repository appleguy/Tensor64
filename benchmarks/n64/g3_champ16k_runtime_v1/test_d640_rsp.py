"""D256/D512 scratch ABI, D640 image budgets, and oracle mirror."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
N64 = Path(os.environ.get("N64_INST", str(Path.home() / ".local/share/n64-toolchain")))
TOOLS = N64 / "bin"
SCRATCH = Path(os.environ.get("T64_RSP_TEST_TMP", tempfile.gettempdir()))
SOURCES = ("rsp_scaled_i4_paired", "rsp_scaled_i4_sched", "rsp_scaled_i4_split",
           "rsp_attention_kv_sched")
# Pinned original D512 SDK-linked .text/.data SHA-256, not preprocessed text.
# Both images must assemble with the same RSP flags, compiler, and linker.
D512_SHA = {
    "rsp_scaled_i4_paired": (
        "0b18176ae5bc62fe498ffbb3aa75089b04a82a251053b38e8a7f63f6d0295340",
        "4f6a91e937d29095037bb46d4d0d70c14db8bd0fa9899567f4d67497efd21a19"),
    "rsp_scaled_i4_sched": (
        "cf595219f09cb1acc4910ab083a84120e9eccca5108ccadf7147de94967efcbf",
        "2bd408a772d77b155c80f9bc0970261303304adeca647a0dfe694e4883553a06"),
    "rsp_scaled_i4_split": (
        "5d444ed291ecfd7cf2039a266efcba5bfe33f3aa8cb6968dec852fa3d2ad4994",
        "2bd408a772d77b155c80f9bc0970261303304adeca647a0dfe694e4883553a06"),
    "rsp_attention_kv_sched": (
        "2c9e16f70d55399422508bdd30cccd88f59d07461277fff6d7bd6929d38560b1",
        "25ed3e0542c221fd3cef0ff1fa3024bb178fbcfd49fcdbb2f681bd404f667b53"),
}
D640_SIZES = {
    "rsp_scaled_i4_paired": (3808, 4096),
    "rsp_scaled_i4_sched": (3656, 4080),
    "rsp_scaled_i4_split": (3680, 4080),
    "rsp_attention_kv_sched": (2336, 3376),
}


def assemble(source, d, target):
    command = [
        str(TOOLS / "mips64-elf-gcc"), "-march=mips1", "-mabi=32",
        "-Wa,--fatal-warnings", f"-DE_D_CFG={d}",
        "-I" + str(N64 / "mips64-elf/include"),
        "-L" + str(N64 / "mips64-elf/lib"),
        "-nostartfiles", "-Wl,-Trsp.ld", "-Wl,--gc-sections",
        "-o", str(target), str(source),
    ]
    subprocess.run(command, check=True, cwd=HERE, capture_output=True, text=True)
    sections = subprocess.check_output(
        [str(TOOLS / "mips64-elf-size"), "-A", str(target)], text=True)
    sizes = {}
    for line in sections.splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] in (".text", ".data"):
            sizes[words[0]] = int(words[1])
    images = {}
    for section in (".text", ".data"):
        out = target.parent / f"{target.name}{section}.bin"
        subprocess.run([str(TOOLS / "mips64-elf-objcopy"), "-j", section,
                        "-O", "binary", str(target), str(out)],
                       check=True, capture_output=True, text=True)
        images[section] = out.read_bytes()
    return sizes, images


def tile_fenced(src):
    """Exact opt-in fence alterations staged by build_g3_stream_decoder_v1.py."""
    def one(needle, repl):
        nonlocal src
        if src.count(needle) != 1:
            raise AssertionError("tile fence assembler source drift: " + needle[:60])
        src = src.replace(needle, repl, 1)
    one(" RSPQ_DefineCommand ScaledGemv_Batch, 32\n",
        " RSPQ_DefineCommand ScaledGemv_Batch, 32\n"
        " RSPQ_DefineCommand ScaledGemv_FenceInit, 4\n")
    one(" bnez t2, .Lbatch_chunk_wait_idle\n nop\n vxor $v00",
        " bnez t2, .Lbatch_chunk_wait_idle\n nop\n"
        " li t4, GV_PARAM\n sw s2, 36(t4)\n vxor $v00")
    one(" jal DMAWaitIdle\n nop\n move ra, s7\n jr ra\n nop",
        " jal DMAWaitIdle\n nop\n li t4, GV_PARAM\n"
        " sw s2, 36(t4)\n move ra, s7\n jr ra\n nop")
    return src + ("\nScaledGemv_FenceInit:\n li t0, GV_PARAM\n"
                  " sw zero, 36(t0)\n jr ra\n nop\n")


class D640Rsp(unittest.TestCase):
    def test_makefile_propagates_width_only_to_nondefault(self):
        text = (ROOT / "benchmarks/n64/heldout_x5_v6/Makefile").read_text()
        self.assertIn("ifneq ($(X5V6_D),512)\nRSPASFLAGS += -DE_D_CFG=$(X5V6_D)\nendif",
                      text)
        for source in SOURCES:
            asm = (HERE / (source + ".S")).read_text()
            if source == "rsp_attention_kv_sched":
                self.assertIn("E_D_CFG == 256 || E_D_CFG == 512 || E_D_CFG == 640", asm)
            else:
                self.assertIn("#if E_D_CFG == 640", asm)
                self.assertIn("#elif E_D_CFG == 512 || E_D_CFG == 256", asm)
        self.assertIn("GV_CACHE_GROUP_CUTOFF 11", (HERE / "rsp_scaled_i4_paired.S").read_text())

    @unittest.skipUnless((TOOLS / "mips64-elf-gcc").is_file() and
                         (TOOLS / "mips64-elf-objcopy").is_file(),
                         "native N64 toolchain not installed")
    def test_linked_d512_identity_and_d640_4096_limits(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix="t64-rsp-d640-") as td:
            folder = Path(td)
            for name in SOURCES:
                observed = {}
                for width in (256, 512, 640):
                    sizes, images = assemble(HERE / (name + ".S"), width,
                                             folder / f"{name}-{width}.elf")
                    observed[width] = images
                    for section in (".text", ".data"):
                        with self.subTest(source=name, width=width, section=section):
                            self.assertEqual(sizes[section], len(images[section]))
                            self.assertLessEqual(sizes[section], 4096)
                    if width in (256, 512):
                        expected = D512_SHA[name]
                        for section, digest in zip((".text", ".data"), expected):
                            self.assertEqual(hashlib.sha256(images[section]).hexdigest(), digest,
                                             f"D{width} scratch ABI regression: {name} {section}")
                    else:
                        self.assertEqual((sizes[".text"], sizes[".data"]), D640_SIZES[name])
                        print(f"{name} D640 IMEM={sizes['.text']}B DMEM={sizes['.data']}B")
                self.assertEqual(observed[256], observed[512],
                                 "D256 must retain the D512 scratch/command image")
                if name == "rsp_attention_kv_sched":
                    self.assertEqual(observed[512], observed[640],
                                     "D640 must preserve per-head KV instructions and state")
            # The default physical build adds a fenced command to paired GEMV.
            fenced_images = {}
            for width in (256, 512, 640):
                staged = folder / f"rsp_g3_fenced_{width}.S"
                staged.write_text(tile_fenced((HERE / "rsp_scaled_i4_paired.S").read_text()))
                sizes, image = assemble(staged, width, folder / f"rsp_g3_fenced_{width}.elf")
                fenced_images[width] = image
                self.assertLessEqual(sizes[".text"], 4096)
                self.assertLessEqual(sizes[".data"], 4096)
                print(f"paired+tile fence D{width} IMEM={sizes['.text']}B DMEM={sizes['.data']}B")
            self.assertEqual(fenced_images[256], fenced_images[512],
                             "fenced D256 must retain the D512 scratch/command image")

    @unittest.skipUnless((TOOLS / "mips64-elf-gcc").is_file(),
                         "native N64 toolchain not installed")
    def test_counter_and_optional_trace_d512_compatibility(self):
        from scripts import build_g3_stream_decoder_v1 as builder
        from benchmarks.n64.g3_champ16k_runtime_v1 import rsp_group_trace_build

        source = tile_fenced((HERE / "rsp_scaled_i4_paired.S").read_text())
        counted = builder.instrument_group_counter(source)
        self.assertEqual(counted.count("sw t1, 40(t0)"), 1)
        self.assertLess(counted.index("sw t1, 40(t0)"),
                        counted.index("#if E_D_CFG == 640\n /* The only W0 DMA"))
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix="t64-rsp-counters-") as td:
            folder = Path(td)
            src = folder / "rsp_g3_counted.S"
            src.write_text(counted)
            counted_images = {}
            for width in (256, 512, 640):
                size, image = assemble(src, width, folder / f"counted-{width}.elf")
                counted_images[width] = image
                self.assertLessEqual(size[".text"], 4096)
                self.assertLessEqual(size[".data"], 4096)
                if width == 512:
                    _, old = assemble(ROOT / "benchmarks/n64/g3_group_counter_probe/rsp_scaled_i4.S",
                                      512, folder / "counted-original.elf")
                    self.assertEqual(image, old,
                                     "D512 counter overlay must match frozen assembler fixture")
                print(f"paired+tile+count D{width} IMEM={size['.text']}B DMEM={size['.data']}B")
            self.assertEqual(counted_images[256], counted_images[512],
                             "counted D256 must retain the D512 scratch/command image")
            trace = rsp_group_trace_build.instrument(source)
            src.write_text(trace)
            size, _ = assemble(src, 512, folder / "trace-512.elf")
            self.assertLessEqual(size[".text"], 4096)
            self.assertLessEqual(size[".data"], 4096)
            print(f"paired+tile+trace D512 IMEM={size['.text']}B DMEM={size['.data']}B")
            with self.assertRaises(subprocess.CalledProcessError) as ex:
                assemble(src, 640, folder / "trace-640.elf")
            self.assertIn("D640 RSP trace exceeds DMEM", ex.exception.stderr)

    def test_host_randomized_bit_exact_gemv_and_kv(self):
        cc = shutil.which("cc")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix="t64-d640-mirror-") as td:
            for ctx, count in ((128, 196608), (256, 327680)):
                exe = Path(td) / f"d640-rsp-reference-ctx{ctx}"
                subprocess.run([
                    cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-fno-fast-math", "-ffp-contract=off", "-DE_D_CFG=640",
                    f"-DE_CTX_CFG={ctx}", str(HERE / "test_d640_rsp_reference.c"),
                    str(ROOT / "benchmarks/n64/e2e_decoder_v1/e2e_core.c"),
                    "-lm", "-o", str(exe),
                ], check=True, capture_output=True, text=True, cwd=ROOT)
                p = subprocess.run([str(exe)], check=True, text=True, capture_output=True)
                self.assertIn("PASS D640 RSP C mirror: GEMV 480 randomized tensors/181760", p.stdout)
                self.assertIn(f"KV 128 randomized states/{count} exact K/V int32 dots", p.stdout)
                self.assertIn(f"{ctx} positions", p.stdout)
                print(p.stdout.strip())


if __name__ == "__main__":
    unittest.main()
