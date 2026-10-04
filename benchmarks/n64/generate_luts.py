import math

# Generate falcon_luts.h
exp_size = 128
silu_size = 256

exp_min, exp_max = -16.0, 0.0
silu_min, silu_max = -8.0, 8.0

exp_vals = []
for i in range(exp_size):
    x = exp_min + i * (exp_max - exp_min) / (exp_size - 1)
    exp_vals.append(math.exp(x))

silu_vals = []
for i in range(silu_size):
    x = silu_min + i * (silu_max - silu_min) / (silu_size - 1)
    val = x / (1.0 + math.exp(-x))
    silu_vals.append(val)

with open("/Volumes/NVM/AI Coding Projects/Tensor64-work/benchmarks/n64/falcon_luts.h", "w") as f:
    f.write("#ifndef FALCON_LUTS_H\n")
    f.write("#define FALCON_LUTS_H\n\n")
    f.write("#include <math.h>\n\n")
    
    # Exp LUT
    f.write("#define T64_EXP_LUT_SIZE 128\n")
    f.write("#define T64_EXP_MIN -16.0f\n")
    f.write("#define T64_EXP_MAX 0.0f\n\n")
    f.write("static const float t64_softmax_exp_lut_128[T64_EXP_LUT_SIZE] = {\n")
    for i, val in enumerate(exp_vals):
        comma = "," if i < len(exp_vals) - 1 else ""
        f.write(f"    {val:.8f}f{comma}")
        if (i + 1) % 4 == 0:
            f.write("\n")
        else:
            f.write(" ")
    f.write("};\n\n")
    
    # Exp inline function
    f.write("static inline float t64_fast_exp_lut128(float x) {\n")
    f.write("    if (x <= -16.0f) return 0.0f;\n")
    f.write("    if (x >= 0.0f) return 1.0f;\n")
    f.write("    float scaled = (x - (-16.0f)) * (127.0f / 16.0f);\n")
    f.write("    int idx = (int)scaled;\n")
    f.write("    if (idx > 126) idx = 126;\n")
    f.write("    float frac = scaled - (float)idx;\n")
    f.write("    float y0 = t64_softmax_exp_lut_128[idx];\n")
    f.write("    float y1 = t64_softmax_exp_lut_128[idx + 1];\n")
    f.write("    return y0 + frac * (y1 - y0);\n")
    f.write("}\n\n")

    # SiLU LUT
    f.write("#define T64_SILU_LUT_SIZE 256\n")
    f.write("#define T64_SILU_MIN -8.0f\n")
    f.write("#define T64_SILU_MAX 8.0f\n\n")
    f.write("static const float t64_silu_lut_256[T64_SILU_LUT_SIZE] = {\n")
    for i, val in enumerate(silu_vals):
        comma = "," if i < len(silu_vals) - 1 else ""
        f.write(f"    {val:.8f}f{comma}")
        if (i + 1) % 4 == 0:
            f.write("\n")
        else:
            f.write(" ")
    f.write("};\n\n")

    # SiLU inline function
    f.write("static inline float t64_fast_silu_lut256(float x) {\n")
    f.write("    if (x <= -8.0f) return 0.0f;\n")
    f.write("    if (x >= 8.0f) return x;\n")
    f.write("    float scaled = (x - (-8.0f)) * (255.0f / 16.0f);\n")
    f.write("    int idx = (int)scaled;\n")
    f.write("    if (idx > 254) idx = 254;\n")
    f.write("    float frac = scaled - (float)idx;\n")
    f.write("    float y0 = t64_silu_lut_256[idx];\n")
    f.write("    float y1 = t64_silu_lut_256[idx + 1];\n")
    f.write("    return y0 + frac * (y1 - y0);\n")
    f.write("}\n\n")

    f.write("#endif // FALCON_LUTS_H\n")
print("Successfully generated falcon_luts.h via python script.")
