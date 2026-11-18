import pytest

from codesign.event_sim.audit_falcon_w8_native_timing import PAYLOAD, SAMPLED, audit, parse


def sample():
    def profile(kind, n):
        return (f"T64BENCH,SMOL_{kind},n={n},total_ticks=100,dma_ticks=80,rsp_ticks=0,"
                f"epilogue_ticks=0,quant_ticks=1,attn_ticks=2,norm_act_ticks=3,"
                f"rom_bytes={PAYLOAD},heap_used=0")

    lines = [
        "T64BENCH,SMOL_INIT,ctx=192,max_prompt=1,heap_used=0,rdram=8388608",
        "T64BENCH,SMOL_PROMPT,index=1,tokens=1,label=What is gravity?",
        profile("PREFILL", 1),
        "T64BENCH,SMOL_PREFILL_HEAD,head_ticks=20",
    ]
    for step in SAMPLED:
        lines.extend([profile("STEP", step), f"T64BENCH,SMOL_STEP_SPLIT,n={step},fwd=75,head=25"])
    lines.extend([
        "T64BENCH,SMOL_TEXT_DONE,generated=128,prompt_tokens=1",
        "T64BENCH,SMOL_RUN_DONE,1",
        "native falcon decoder: ok",
    ])
    return ("\n".join(lines) + "\n").encode()


def test_two_overlapping_views_are_not_additive():
    prefill, steps = parse(sample())
    assert prefill == dict(total=100, synchronous_read_wrapper=80, outside_read_wrapper=20, head_inclusive=20)
    assert [r["step"] for r in steps] == SAMPLED
    assert steps[-1] == dict(step=120, total=100, synchronous_read_wrapper=80, outside_read_wrapper=20,
                             forward_inclusive=75, head_inclusive=25)


@pytest.mark.parametrize("before, after, error", [
    (b"fwd=75,head=25", b"fwd=75,head=26", "inconsistent step split"),
    (b"dma_ticks=80", b"dma_ticks=101", "measurement scope"),
    (b"rom_bytes=103071744", b"rom_bytes=103199232", "measurement scope"),
    (b"SMOL_STEP,n=10,", b"SMOL_STEP,n=11,", "inconsistent step split"),
    (b"SMOL_STEP,n=120,", b"SMOL_STEP,n=130,", "wrong sparse step grid"),
    (b"SMOL_PREFILL,n=1,", b"SMOL_OTHER,n=1,", "missing native prefill"),
    (b"T64BENCH,SMOL_TEXT_DONE", b"T64BENCH,SMOL_STEP_SPLIT,n=120,fwd=75,head=25\nT64BENCH,SMOL_TEXT_DONE", "orphan split"),
    (b"T64BENCH,SMOL_TEXT_DONE", b"T64BENCH,SMOL_ERROR,io\nT64BENCH,SMOL_TEXT_DONE", "native error marker"),
    (b"native falcon decoder: ok\n", b"native falcon decoder: ok", "torn native log"),
])
def test_refuses_inconsistent_timing_archive(before, after, error):
    data = sample().replace(before, after, 1)
    if error == "wrong sparse step grid":
        data = data.replace(b"SMOL_STEP_SPLIT,n=120,", b"SMOL_STEP_SPLIT,n=130,", 1)
    with pytest.raises(ValueError, match=error):
        parse(data)


def test_pin_even_if_semantically_valid(tmp_path):
    log = tmp_path / "host" / "native.stderr"
    log.parent.mkdir()
    log.write_bytes(sample())
    with pytest.raises(ValueError, match="pin mismatch: host"):
        audit(tmp_path)
