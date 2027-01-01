"""Can one block-quantized matrix be one MLIR operation? StableHLO composite and custom_call, quant types, IREE."""
import re

import jax
import jax.numpy as jnp
import numpy as np
from iree import compiler, runtime
from jax import export, lax


def dequantize_multiply(x, values, scales, fmt="q4k"):    # The plain decomposition: 32 values share a scale.
    return x @ (values.astype(jnp.float32) * jnp.repeat(scales, 32, axis=1)).T


block_matmul = lax.composite(dequantize_multiply, name="t64.block_matmul")
rng = np.random.default_rng(0)
x, values, scales = rng.random((1, 128), "float32"), rng.integers(-127, 128, (64, 128)).astype("int8"), rng.random((64, 4), "float32") / 127
text = export.export(jax.jit(lambda a, b, c: block_matmul(a, b, c, fmt="q4k")))(x, values, scales).mlir_module()
print("1. JAX export keeps one composite:", text.count("stablehlo.composite"), "| line:", next(l.strip()[:230] for l in text.splitlines() if "stablehlo.composite" in l))

lowered = compiler.compile_str(text, input_type="stablehlo", extra_args=["--compile-to=input"], target_backends=["llvm-cpu"]).decode()
print("2. IREE after its StableHLO input pass: composite op left:", "stablehlo.composite" in lowered, "| matmul-like linalg ops:", len(re.findall(r"linalg\.(generic|dot_general|matmul)", lowered)))
module = compiler.compile_str(text, input_type="stablehlo", target_backends=["llvm-cpu"])
vm = runtime.load_vm_flatbuffer(module, driver="local-task")
got = vm.main(x, values, scales).to_host()
print("3. IREE runs the decomposition, largest error against numpy:", float(np.abs(got - dequantize_multiply(x, values, scales)).max()))

custom = """func.func @main(%a: tensor<1x128xf32>, %w: tensor<9728xi8>) -> tensor<1x64xf32> {
  %0 = stablehlo.custom_call @t64.block_matmul(%a, %w) {mhlo.backend_config = {fmt = "q4k"}} : (tensor<1x128xf32>, tensor<9728xi8>) -> tensor<1x64xf32>
  return %0 : tensor<1x64xf32>
}"""
for label, args in (("4. custom_call parses and survives to IREE input:", ["--compile-to=input"]), ("5. custom_call compiled for a CPU without our implementation:", [])):
    try:
        out = compiler.compile_str(custom, input_type="stablehlo", extra_args=args, target_backends=["llvm-cpu"])
        print(label, "ok", "t64" in out.decode(errors="ignore"))
    except compiler.CompilerToolError as e:
        print(label, "refused:", next((l.strip()[:170] for l in str(e).splitlines() if "error:" in l), str(e)[:170]))

from iree.compiler import ir
for bits in (4, 6):
    for name, body in (
        (f"quant dialect i{bits} with 16x16 block scales", f"func.func private @f(tensor<32x32x!quant.uniform<i{bits}:f32:{{0:16,1:16}}, {{{{0.1,0.1}},{{0.1,0.1}}}}>>)"),
        (f"StableHLO negate of i{bits}", f"func.func @f(%a: tensor<4xi{bits}>) -> tensor<4xi{bits}> {{ %0 = stablehlo.negate %a : tensor<4xi{bits}>\n return %0 : tensor<4xi{bits}> }}")):
        try:
            compiler.compile_str(body if "func.func @f" in body else body, input_type="stablehlo" if "stablehlo" in body else "auto", extra_args=["--compile-to=input"], target_backends=["llvm-cpu"])
            print("6.", name, ": accepted")
        except compiler.CompilerToolError as e:
            print("6.", name, ": refused:", next((l.strip()[:160] for l in str(e).splitlines() if "error:" in l), str(e)[:160]))
