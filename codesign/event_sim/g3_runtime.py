"""Evidence and byte geometry for the synthetic G3 guarded runtime.

This is not a timing model: the four G3_BUSY_CHAIN bins observe a chain
state and CPU queue waits, not PI DMA, RSP execution, or CPU utilization.
In particular, never apportion them among individual operations as though
those service times were measured.  The old lean_runtime is a different
runtime and must not be used as a G3 prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

GROUPS = 5
LAYERS_PER_GROUP = 2
RING_SLOTS = 3
GROUP_BYTES = {"attention": 660_480, "shared_ffn": 1_089_792,
               "selected_expert": 990_720, "norm_step": 16_384}
INPUT_ROW_BYTES = 272
SD_BYTES = 4096
LAYER_BYTES = sum(GROUP_BYTES.values()) // LAYERS_PER_GROUP
RING_BYTES = RING_SLOTS * LAYER_BYTES

# Immutable receipts for two explicit configurations and the default build.
RECEIPTS = {
    "default_v1": "495aa075064e127e991d0e099035544437744a3ec11d194cea5a85d8d2f41b8b",
    "combined_v2": "7d0c95ce4daa6c3ba2fcb99abf51fba56f1034484b58c5505862d381d113fd98",
    "combined_v3": "e4015e849816b0e66e335634ed7606f09df3178c60fca04c22363eb8fc6ab8cd",
}


@dataclass(frozen=True)
class ChainReceipt:
    tokens: int
    hz: int
    bins_ticks: tuple[int, int, int, int]
    pi_bytes: int
    sampler_ticks: int
    sha256: str

    @property
    def bins_ms_per_token(self) -> tuple[float, ...]:
        return tuple(v * 1000 / (self.hz * self.tokens) for v in self.bins_ticks)

    @property
    def elapsed_ms_per_token(self) -> float:
        return sum(self.bins_ms_per_token)

    @property
    def observed_pi_bytes_per_token(self) -> float:
        return self.pi_bytes / self.tokens

    def pi_floor_ms(self, assumed_bytes_per_second: float) -> float:
        """Bandwidth floor only, assuming the observed byte rate is sustainable.

        Neither PI setup nor shared SD/cart contention is included. The
        finite capture's byte count need not equal logical bytes/token.
        """
        if assumed_bytes_per_second <= 0:
            raise ValueError("bandwidth must be positive")
        return 1000 * self.observed_pi_bytes_per_token / assumed_bytes_per_second


def _record(text: str, tag: str) -> dict[str, str]:
    prefix = 'T64BENCH,' + tag + ','
    matches = [line for line in text.splitlines() if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {tag} record")
    fields = {}
    for part in matches[0][len(prefix):].split(','):
        key, sep, value = part.partition('=')
        if not sep or key in fields:
            raise ValueError(f"malformed {tag} record")
        fields[key] = value
    return fields


def load_receipt(path: str | Path, expected_sha256: str) -> ChainReceipt:
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError("telemetry SHA-256 mismatch")
    text = data.decode('utf-8')
    chain = _record(text, 'G3_BUSY_CHAIN')
    io = _record(text, 'G3_PROFILE_IO')
    sampler = _record(text, 'G3_T75_SUMMARY')
    bins = tuple(int(v) for v in chain['bins_ticks'].split(':'))
    tokens, hz = int(io['tokens']), int(chain['ticks_per_sec'])
    if (len(bins) != 4 or any(v < 0 for v in bins) or tokens <= 0 or hz <= 0
            or int(sampler['count']) != tokens or int(io['ticks_per_sec']) != hz
            or int(sampler['ticks_per_sec']) != hz):
        raise ValueError('inconsistent telemetry')
    pi_bytes, sampler_ticks = int(io['pi_bytes']), int(sampler['total_ticks'])
    if pi_bytes < 0 or sampler_ticks < 0:
        raise ValueError('negative telemetry')
    return ChainReceipt(tokens, hz, bins, pi_bytes, sampler_ticks, digest)
