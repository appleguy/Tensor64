"""Bind an accepted external CP0 Count calibration to a physical resource profile."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json, validate_resource_manifest


class CountClockBindingError(ValueError):
    """Raised when a Count calibration cannot safely bind to a hardware profile."""


# Nintendo's RI definition aliases RI_REFRESH as RI_COUNT and documents bit 16
# as the current refresh bank. That bit can legitimately differ between two
# otherwise identical runtime captures. Preserve the raw values in provenance,
# but mask only this dynamic bit when comparing stable RDRAM configuration
# across captures. All other RI_REFRESH bits remain identity-bearing.
_RI_REFRESH_DYNAMIC_REFRESH_BANK_MASK = 1 << 16


def _canonical_rdram_identity(registers: Any) -> dict[str, Any]:
    if not isinstance(registers, dict):
        return {}
    canonical = copy.deepcopy(registers)
    refresh = canonical.get("refresh")
    if isinstance(refresh, int) and not isinstance(refresh, bool):
        canonical["refresh"] = refresh & ~_RI_REFRESH_DYNAMIC_REFRESH_BANK_MASK
    return canonical


def _require_calibration_id(value: Any) -> str:
    prefix = "t64:count_calibration:v1:"
    suffix = value[len(prefix):] if isinstance(value, str) else ""
    if (
        not isinstance(value, str)
        or not value.startswith(prefix)
        or len(suffix) != 24
        or any(ch not in "0123456789abcdef" for ch in suffix)
    ):
        raise CountClockBindingError("count_calibration_id is not a stable v1 ID")
    return value


def bind_count_clock(
    resource_manifest: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    validate_resource_manifest(resource_manifest)
    hardware = resource_manifest["hardware_profile"]
    if hardware["profile_kind"] != "physical":
        raise CountClockBindingError("Count calibration can bind only to a physical profile")
    if hardware["provenance"]["status"] != "runtime_captured":
        raise CountClockBindingError("resource profile is not runtime-captured")
    capture = hardware["provenance"].get("capture")
    if not isinstance(capture, dict):
        raise CountClockBindingError("resource profile lacks runtime capture provenance")

    if calibration.get("schema") != "tensor64.count_calibration.v1":
        raise CountClockBindingError("unsupported Count calibration schema")
    if calibration.get("guest_clock") != "cp0_count":
        raise CountClockBindingError("Count calibration uses the wrong guest clock")
    calibration_id = _require_calibration_id(calibration.get("count_calibration_id"))
    fit = calibration.get("fit")
    if not isinstance(fit, dict):
        raise CountClockBindingError("Count calibration lacks fit data")
    if fit.get("accepted_for_seconds_conversion") is not True:
        raise CountClockBindingError("Count calibration did not pass its quality gate")
    identity = calibration.get("hardware_identity")
    if not isinstance(identity, dict):
        raise CountClockBindingError("Count calibration is not hardware-identity-bound")

    expected_cpu = capture.get("cpu_identity")
    observed_cpu = {
        "cp0_prid": identity.get("cp0_prid"),
        "cp1_fcr0": identity.get("cp1_fcr0"),
    }
    if observed_cpu != expected_cpu:
        raise CountClockBindingError("Count calibration CPU identity does not match resource profile")
    if identity.get("pi_registers") != hardware["pi_profile"].get("registers"):
        raise CountClockBindingError("Count calibration PI registers do not match resource profile")
    calibration_rdram = identity.get("rdram_registers")
    resource_rdram = hardware["rdram_profile"].get("registers")
    if _canonical_rdram_identity(calibration_rdram) != _canonical_rdram_identity(
        resource_rdram
    ):
        raise CountClockBindingError(
            "Count calibration RDRAM registers do not match resource profile"
        )

    count_provenance = capture.get("count_clock_provenance")
    if not isinstance(count_provenance, dict):
        raise CountClockBindingError("resource profile lacks Count clock provenance")
    if count_provenance.get("clock_domain") != "cp0_count":
        raise CountClockBindingError("resource profile has the wrong Count clock domain")
    if count_provenance.get("rate_source") != "nominal_unverified":
        raise CountClockBindingError(
            "resource profile must preserve its original nominal-unverified capture provenance"
        )
    nominal = count_provenance.get("nominal_ticks_per_second")
    if identity.get("nominal_ticks_per_second") != nominal:
        raise CountClockBindingError("Count calibration nominal rate does not match capture provenance")

    try:
        estimate = float(fit["ticks_per_second_estimate"])
        lower = float(fit["ticks_per_second_lower_bound"])
        upper = float(fit["ticks_per_second_upper_bound"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CountClockBindingError("Count calibration has invalid fitted rate bounds") from exc
    if not (0.0 < lower <= estimate <= upper):
        raise CountClockBindingError("Count calibration fitted rate/bounds are inconsistent")
    telemetry_sha = identity.get("identity_telemetry_sha256")
    if (
        not isinstance(telemetry_sha, str)
        or len(telemetry_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in telemetry_sha)
    ):
        raise CountClockBindingError("Count calibration lacks a valid identity telemetry SHA-256")

    binding_id = stable_id(
        "count_clock_binding",
        hardware["hardware_profile_id"],
        calibration_id,
        capture["run_id"],
        telemetry_sha,
    )
    return {
        "schema": "tensor64.count_clock_binding.v1",
        "count_clock_binding_id": binding_id,
        "hardware_profile_id": hardware["hardware_profile_id"],
        "calibration_revision": hardware["calibration_revision"],
        "source_capture_run_id": capture["run_id"],
        "count_calibration_id": calibration_id,
        "clock_domain": "cp0_count",
        "rate_source": "external_calibrated",
        "ticks_per_second_estimate": estimate,
        "ticks_per_second_lower_bound": lower,
        "ticks_per_second_upper_bound": upper,
        "identity_telemetry_sha256": telemetry_sha,
        "rdram_identity_normalization": {
            "ri_refresh_dynamic_mask": _RI_REFRESH_DYNAMIC_REFRESH_BANK_MASK,
            "reason": "RI_REFRESH bit 16 is the live refresh-bank state",
        },
    }


def ticks_to_seconds(ticks: int, binding: dict[str, Any]) -> float:
    if not isinstance(ticks, int) or isinstance(ticks, bool) or ticks < 0:
        raise CountClockBindingError("ticks must be a non-negative integer")
    if binding.get("schema") != "tensor64.count_clock_binding.v1":
        raise CountClockBindingError("unsupported Count clock binding schema")
    rate = float(binding["ticks_per_second_estimate"])
    if rate <= 0.0:
        raise CountClockBindingError("Count clock binding rate must be positive")
    return ticks / rate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-manifest", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        resource = load_json(args.resource_manifest)
        calibration = load_json(args.calibration)
        binding = bind_count_clock(resource, calibration)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "count_clock_binding_id": binding["count_clock_binding_id"],
        "hardware_profile_id": binding["hardware_profile_id"],
        "count_calibration_id": binding["count_calibration_id"],
        "ticks_per_second_estimate": binding["ticks_per_second_estimate"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
