# Tensor64 self-hosted CI

Updated 2026-10-05.

Tensor64 CI follows the hardened pattern already used by `appleguy/z-archive`: private self-hosted runners, a dedicated non-admin runner identity, pinned GitHub Actions, fork-origin PR rejection, and platform-specific labels.

## Runner topology

- **Mac Pro:** `tensor64-ci-macos-scotts-mac-pro`
  - labels: `self-hosted`, `macOS`, `ARM64`, `tensor64-ci-macos`
  - runs as non-admin user `agent`
  - launchd service, sandboxed away from interactive user homes and `/Volumes`
  - owns the authoritative native Falcon golden gate
WRX80 WSL2 (`z-agent-ubuntu`) is the preferred Linux expansion point for future x86_64 co-design/simulation gates. It should use a dedicated non-admin `agent` account and a repository-scoped `tensor64-ci-linux-wrx80` runner label. It is not required by the initial workflow; the WRX80 `gh` client was unauthenticated when this CI was installed, so Linux registration is intentionally deferred rather than passing runner credentials between hosts.

The Mac runner is repository-scoped to `appleguy/Tensor64` and is separate from the z-archive runner registration even though both share the Mac Pro.

## Security invariants

The workflow refuses to execute fork-origin pull requests on owned hardware. GitHub Actions are pinned by commit. The macOS runner is sandboxed and cannot read the interactive Tensor64 checkout on `/Volumes/NVM`; jobs use `actions/checkout` in the runner work directory.

Do not relax these restrictions to make a test pass. Provision dependencies into runner-owned locations instead.

## Falcon golden asset

The required Falcon model pack is intentionally not tracked by Git. The Mac runner receives a runner-owned copy at `/Users/agent/.cache/tensor64/falcon-h1-tiny-90m-g64.t64f`.

CI verifies SHA-256 `4f52583b2d99187e1b6d5e0f7645a469d99e1230efd41927f0afbef256f00237` before every golden run. A missing or mismatched pack fails the job; the golden gate is never silently skipped.

## Current gates

Every push, same-repository pull request, and manual dispatch runs the portable unit gates and the mandatory 24-token native Falcon golden test on the Mac Pro. Linux parity can be added on WRX80 WSL2 when a Linux-only dependency or co-design workload justifies it.

Ares and physical N64/SummerCart64 execution are deliberately not blocking gates yet. They should be added as separately serialized, artifact-producing jobs after resource ownership, watchdog behavior, and cleanup are made deterministic.

CI complements, rather than replaces, the repository's local pre-commit rule: agents still run the mandatory native Falcon golden command before every commit. Small, coherent commits remain preferred; CI provides a durable shared checkpoint for each pushed state.
