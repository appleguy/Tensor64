"""Reproduce historical console analyses from verified private mirrors.

Keys are relative to the original evidence tree. Hashes identify a recovery
copy, not an independent attestation or a new measurement. Keep measurements
used by the post-prediction scorer separate from the calibration reader.
"""
from hashlib import sha256
import os
from pathlib import Path

ARCHIVE = Path("/Volumes/NVM/Tensor64-Private/working")
CALIBRATION = {
    "rsp_dma_hide_probe/run_20261024_192136/capture.analysis.json": "f601a1becf90c978218e5e8cf2f18d8022d1330e500f66f9f79acb7713f494e6",
    "rsp_dma_hide_probe/run_20261024_192215/capture.analysis.json": "9ef058c7812a66bcf1818f45de5e4e9a023a803449e2d57bc9f3797009990cd4",
    "rsp_dma_hide_probe/rep_20261116_1/capture.analysis.json": "f03660b579345055134535f9f8bff8785774ae2b3767cca579a41cdb5021672a",
    "rsp_dma_hide_probe/rep_20261116_2/capture.analysis.json": "70adf69d6469c7bc4b27e15dd39c69668b97503014321b5a44c09e4da58ec401",
    "rsp_stopwatch_probe/run_20261024_1901/capture.analysis.json": "ea98cb1a2a52a5c882565c0f589cd8e32c8f5f923e0871b02bc2460eae1f421e",
    "rsp_stopwatch_probe/rep_20261116_1/capture.analysis.json": "f806bf6fadb1d1a2a4afb16b8fd4b4290fa5597fbd29791060d754f37adb8ade",
    "rsp_stopwatch_probe/rep_20261116_2/capture.analysis.json": "9400ac4aaddcfac90754d013e645ef697a54fb19f4b2816c8c3eaab51e4e2733",
    "rsp_lane_sum_probe/run_20261024_2056/capture.analysis.json": "2985abf9bf1e269954e0eaac3e2456f5a7f0edc015649c9a236cb565c43199cb",
    "rsp_lane_sum_probe/rep_20261116_1/capture.analysis.json": "78f19921adabf6ea89e7dd4a1b175e4e4ffe9c4e7719e7e4b31cd528a9277c81",
    "rsp_lane_sum_probe/rep_20261116_2/capture.analysis.json": "add8e955ad03d8ec012536c40c327873ba50f497316d53a621a106b0b9ed410d",
    "rsp_pairing_ident_probe/run_20261116_1/verify.json": "c25bb4b905fd331d10f2fd2b6a3bcc18834712cead87157e92fff91b2470668a",
    "b-vi34-sft-rom/run-phys1/result.json": "e5e804c9bd7c0f3b008d4b7cf942cd9a85d348d31ace8213017a9635afda170c",
    "b-vi34-sft-rom/run-phys1/telemetry.txt": "faba2df7336ab2f73158b2eb04b88dec1e2872dc71f456755faea1b88df82617"
}
HOLDOUT = {
    "g3_synth_champion_v1/runtime_binding/t75_pass28c_default_run_v1/result.json": "b75f0fc05aab89a4eea958af288f202524cb623b35fae616718a4ecd073a8fa7",
    "t64_gate_guest_dev_physical_run2/result.json": "0dc51c23d18ecb5ca0c7eb00a82ab7f752232fcb9826f6ca089b83c0fa19c640",
    "g3_synth_champion_v1/runtime_binding/t64_ring_two_slot_run_v1/result.json": "4fabbc7a1d0bdd6f38ca29d2faea2b04449310921678f3d0cd6fd509c7f29982",
    "t64_tok_sc64_128_a1/result.json": "26576f35aa6ef568735e4aa5cfac6d683b049665677b3cb05be205c5711aebaf",
    "t64_tok_sc64_128_a2/result.json": "1d3b264437d20161761c2da699acf2ed94fd8160dea10360463ae4c7244d3e05",
    "t64_tok_sc64_128_b1/result.json": "1beaf4665cbbd7edeb013510f3107890349bfcf4d70c518a9c6c92c3779f3fb3",
    "t64_tok_sc64_128_b2/result.json": "c2e54ec7ad50df23480e250b664b77318285fedf4866be10a72e2aeeb7a929ab"
}


def _read(source: Path, rows: dict[str, str], env: str) -> str:
    key = source.relative_to(ARCHIVE).as_posix()
    if key not in rows:
        raise ValueError(f"unregistered {env} source {source}")
    root = Path(os.environ.get(env, ARCHIVE)).resolve(strict=True)
    path = root / key
    if path.resolve(strict=True) != path:
        raise ValueError(f"indirect evidence path: {path}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != rows[key]:
        raise ValueError(f"receipt digest mismatch: {key}")
    return data.decode("utf-8")


def calibration(source: Path) -> str:
    return _read(source, CALIBRATION, "T64_CALIBRATION_ROOT")


def holdout(source: Path) -> str:
    return _read(source, HOLDOUT, "TICK_HOLDOUT_ROOT")
