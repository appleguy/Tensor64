"""DOM1 timing comparison for trained G3 ROM builds."""

FAST = [5, 4, 15, 0]
SLOW = [5, 5, 15, 1]


def manifest_timing(manifest):
    pi = manifest.get('pi_fast')
    flags = manifest.get('build_flags')
    if flags is not None:
        if not isinstance(flags, list):
            raise ValueError('invalid build flags in PI manifest')
        fast_flag = '-DX5V6_PI_FAST=1' in flags
        if fast_flag != (pi is not None):
            raise ValueError('PI manifest timing disagrees with build flags')
    if pi is None:
        return SLOW.copy()  # legacy manifests omit the opt-in when disabled
    if not isinstance(pi, dict) or pi.get('enabled') is not True:
        raise ValueError('invalid PI timing in baseline/build manifest')
    timing = pi.get('dom1')
    if not isinstance(timing, list) or len(timing) != 4 or any(type(x) is not int for x in timing):
        raise ValueError('invalid DOM1 timing in baseline/build manifest')
    return timing.copy()


def check_timing(actual, baseline, allow_drift=False):
    if actual != baseline and not allow_drift:
        raise ValueError(f'DOM1 timing {actual} differs from baseline {baseline}; '
                         'use --g3-allow-pi-timing-drift to override')
