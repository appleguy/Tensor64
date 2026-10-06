# Tensor64 self-hosted CI

Updated 2026-10-05.

Tensor64 CI follows the hardened pattern already used by `appleguy/z-archive`: private self-hosted runners, a dedicated non-admin runner identity, pinned GitHub Actions, fork-origin PR rejection, and platform-specific labels.

## Runner topology

- **Mac Pro:** `tensor64-ci-macos-scotts-mac-pro`
  - labels: `self-hosted`, `macOS`, `ARM64`, `tensor64-ci-macos`
  - runs as non-admin user `agent`
  - launchd service, sandboxed away from interactive user homes and `/Volumes`
  - owns the default macOS portable/core CI gates; the historical Falcon
    regression utilities are opt-in only
WRX80 WSL2 (`z-agent-ubuntu`) is the preferred Linux expansion point for future x86_64 co-design/simulation gates. It should use a dedicated non-admin `agent` account and a repository-scoped `tensor64-ci-linux-wrx80` runner label. It is not required by the initial workflow; the WRX80 `gh` client was unauthenticated when this CI was installed, so Linux registration is intentionally deferred rather than passing runner credentials between hosts.

The Mac runner is repository-scoped to `appleguy/Tensor64` and is separate from the z-archive runner registration even though both share the Mac Pro.

## Security invariants

The workflow refuses to execute fork-origin pull requests on owned hardware. GitHub Actions are pinned by commit. The macOS runner is sandboxed and cannot read the interactive Tensor64 checkout on `/Volumes/NVM`; jobs use `actions/checkout` in the runner work directory.

Do not relax these restrictions to make a test pass. Provision dependencies into runner-owned locations instead.

## Optional legacy Falcon regression asset

The historical Falcon model pack is intentionally not tracked by Git. A
runner-owned copy may be provisioned at
`/Users/agent/.cache/tensor64/falcon-h1-tiny-90m-g64.t64f` when explicitly
running Falcon-local regression work.

`scripts/ci/run-falcon-golden.sh` is an opt-in semantic regression and no
longer requires a particular pack SHA. The separate
`scripts/ci/verify-falcon-pack.sh` utility preserves the legacy SHA-256
`4f52583b2d99187e1b6d5e0f7645a469d99e1230efd41927f0afbef256f00237`
only for explicit provenance / byte-identity checks. That SHA is not a default
CI gate, commit gate, or constraint on new model packs.

## Current gates

Every push, same-repository pull request, and manual dispatch runs the
portable/core unit gates on the Mac Pro. Historical Falcon exact-output and
exact-pack checks are not part of default CI; run them only when an explicitly
scoped Falcon compatibility task calls for them. Linux parity can be added on
WRX80 WSL2 when a Linux-only dependency or co-design workload justifies it.

Ares and physical N64/SummerCart64 execution are deliberately not blocking gates yet. They should be added as separately serialized, artifact-producing jobs after resource ownership, watchdog behavior, and cleanup are made deterministic.

CI complements, rather than replaces, subsystem-appropriate local
verification. Agents should run the narrowest deterministic tests that exercise
the changed contract before committing. Small, coherent commits remain
preferred; CI provides a durable shared checkpoint for each pushed state.
