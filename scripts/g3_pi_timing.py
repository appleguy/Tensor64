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
        timing = SLOW.copy()  # legacy manifests omit the opt-in when disabled
        recorded = manifest.get('g3_runtime', {}).get('dom1_timing', timing)
        if recorded != timing:
            raise ValueError('recorded DOM1 timing disagrees with build flags')
        return timing
    if not isinstance(pi, dict) or pi.get('enabled') is not True:
        raise ValueError('invalid PI timing in baseline/build manifest')
    timing = pi.get('dom1')
    if not isinstance(timing, list) or len(timing) != 4 or any(type(x) is not int for x in timing):
        raise ValueError('invalid DOM1 timing in baseline/build manifest')
    if manifest.get('g3_runtime', {}).get('dom1_timing', timing) != timing:
        raise ValueError('recorded DOM1 timing disagrees with build flags')
    return timing.copy()


def check_timing(actual, baseline, allow_drift=False):
    if actual != baseline and not allow_drift:
        raise ValueError(f'DOM1 timing {actual} differs from baseline {baseline}; '
                         'use --g3-allow-pi-timing-drift to override')


def check_extra_flags(flags):
    if 'X5V6_PI_FAST' in flags:
        raise ValueError('set PI timing with G3 timing options, not --opt')
