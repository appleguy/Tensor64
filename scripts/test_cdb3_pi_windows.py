"""Verify PI independently of the token and checksum oracle."""
import pytest
from scripts.check_cdb3_ares import pi_windows


def case(pwd=3):
    gate = {3:'E3fix-ceea59df',4:'stock'}[pwd]
    receipt = dict(speed_options=dict(pi_fast=True,pi_pwd=pwd,gateware_required=gate),
                   prompt_len=128,decode_tokens=64,prompts=[{},{}])
    windows = [f"T64BENCH,CDB3_PI_FAST,prompt={i},pwd={pwd},gateware_required={gate},tokens=191,"
               "fast_sets=191,slow_sets=192,held=191,readback_fail=0,max_spin_ticks=33,window_prints=0"
               for i in range(2)]
    return windows, receipt


@pytest.mark.parametrize('pwd',[3,4])
def test_profile_and_complete_windows(pwd):
    lines, receipt = case(pwd)
    assert len(pi_windows(lines,receipt)) == 2
    for variant in (lines[:-1], lines + lines[:1], lines[::-1], case(7-pwd)[0]):
        with pytest.raises(ValueError):
            pi_windows(variant,receipt)


@pytest.mark.parametrize('key', ['prompt=1','fast_sets=191','held=191','slow_sets=192','tokens=191',
                                 'window_prints=0','pwd=3','gateware_required=E3fix-ceea59df',
                                 'readback_fail=0'])
def test_profile_defect(key):
    lines, receipt = case()
    lines[1]=lines[1].replace(key,key.split('=')[0]+'=9')
    with pytest.raises(ValueError):
        pi_windows(lines,receipt)


def test_explicit_control():
    lines, receipt = case()
    receipt['speed_options']['pi_fast'] = False
    assert pi_windows([],receipt) == []
    with pytest.raises(ValueError):
        pi_windows(lines,receipt)
