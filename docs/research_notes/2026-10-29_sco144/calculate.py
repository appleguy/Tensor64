"""SCO-144: reproducible storage/density arithmetic, no model or corpus access."""
import json
from pathlib import Path

N = 100_000_000
rows = []
for k in (16, 32, 64):
    for name, size in (
        ("teacher_u32_id_f16_logp_header24", 24 + 6*k),
        ("teacher_u24_id_f16_logp_header24", 24 + 5*k),
        ("projected_u16_id_f16_logp_tail2_flag1", 4*k + 3),
    ):
        rows.append(dict(format=name, k=k, bytes_per_position=size,
                         GB=size*N/1e9, GiB=size*N/(2**30)))

result = {
    "label": "ANALYTIC / UNCLEAN: arithmetic on supplied assumptions, not Tensor64 results",
    "residuals": ["local teacher/tokenizer lineage unverified", "no corpus audit", "no model or hardware evaluation"],
    "positions": N,
    "cache": rows,
    "bytes_per_token_relative_gain": 3.994/3.742-1,
    "tokens_per_equal_byte_reduction": 1-3.742/3.994,
    "bytes_at_256_tokens": {"existing": 256*3.742, "global_mass": 256*3.994},
    "bytes_at_100M_student_tokens": {"existing": N*3.742, "global_mass": N*3.994},
    "teacher_entries_brief": 124893+124,
    "teacher_head_rows_public_example": 128000,
    "full_f16_teacher_125017_GB": N*125017*2/1e9,
    "full_f16_teacher_128000_GB": N*128000*2/1e9,
    "hidden_f16_2048_GB": N*2048*2/1e9,
    "dense_byte_plus_stop_f16_GB_per_100M_rows": N*257*2/1e9,
    "sparse_byte_k16_tail_f32_stop_f16_GB_per_100M_rows": N*(16*3+4+2)/1e9,
    "ALM_math_padded_position_capacity": 5000*64*1024,
    "student_tokens_per_total_parameter": [100_000_000/90_000_000, 200_000_000/90_000_000],
}
assert 24+6*32 == 216
assert 4*32+3 == 131
assert 124893+124 == 125017
assert 2**16 < 125017 < 2**17
assert abs((3.994/3.742)*(3.742/3.994)-1) < 1e-12
out = Path(__file__).with_name("calculations.json")
out.write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
print("PASS: cache widths, vocabulary-ID width, reciprocal density arithmetic; no model tests performed.")
