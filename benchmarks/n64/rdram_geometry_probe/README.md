# Start here: RDRAM geometry probe

This directory contains the probe sources and capture checks for measuring access-pattern timing in Rambus dynamic random-access memory (RDRAM).

- Start with the dated [geometry expansion report](../../../docs/research_notes/2026-10-29_rdram_geometry_expansion_v1.md) for the measured cases, limitations, and follow-up ideas.
- The local files provide the probe implementation, fixtures, and verification scripts; no result is implied by this pointer.
- The report’s next steps call for matched controls and broader placement/transfer cases. Keep physical results tied to their ROM, console configuration, raw capture, and stated evidence limits.
- Boundary v3 matrix captures compare every readable-state bit except MODE current-control mask `0x00C0C0C0` on chips 0/2/4/6 and RI_REFRESH bit 16. They log boot, per-case, and end raw state plus a verifier-recomputed masked-activity count; all other register and PI state remains exact. Older boot/end-only captures still use exact equality.
- Correct RI labels are `ri_select` at `0xA470000C`, `ri_refresh` at `0xA4700010`, `ri_latency` at `0xA4700014`, and `ri_error` at `0xA4700018`. Stability-log parsing accepts the prior shifted labels at the same addresses and reports canonical names.
