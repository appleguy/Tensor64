# N6 SC64 cartridge and SD asset map

**Status:** UNCLEAN. The pinned SC64 address map is validated. SCO-133 provides grouped packer sizes for 103 tensors, but the trained export, section offsets, runtime ABI, and access trace are absent. No clean fit, performance, or quality claim follows.

## Files

- `media_map_v1.json`: versioned medium, mapped-region, read/write lifecycle, source provenance, candidate placeholders, and page-cache policy.
- `candidate_export_inventory_v1.json`: retained SCO-133 grouped-size inventory; it records source hashes and explicitly leaves the trained image and placement unresolved.
- `validate_asset_map.py`: fail-closed interval and lifecycle validator, capacity comparison, mode enumeration, and synthetic LRU/page-service model.
- `self_test_results_v1.json`: boundary and collision fixture results.
- `mode_matrix_v1.json`: 16 combinations of debug, save, DD, and paging flags. Candidate modes remain indeterminate while asset sections are unresolved.
- `capacity_comparison_v1.json`: flat-repack capacity arithmetic, SD backing bytes, and synthetic aggregate-extent validation.
- `page_cache_comparison_v1.json`: page fills, hits, duplicate transfers, LRU evictions, and p99 service deadlines.
- `candidate_validation_v1.json`: expected fail-closed result for the missing candidate sections.
- `lead_crc_read_recipe_v1.json`: deterministic CRC readback recipe, prepared but not executed.
- `fixtures/`: sparse all-zero aggregate extents only. They contain no trained tensors and do not establish a tensor-level same-layout export.

## Commands

Run from the shared workspace root:

```bash
python3 novel_n6_asset_map/validate_asset_map.py --mode self-test
python3 novel_n6_asset_map/validate_asset_map.py --mode all-modes
python3 novel_n6_asset_map/validate_asset_map.py --mode capacity
python3 novel_n6_asset_map/validate_asset_map.py --mode cache
python3 novel_n6_asset_map/validate_asset_map.py --mode candidate
```

The candidate command exits `3` while any runtime-read asset remains unresolved or unbacked. `--mode self-test` exits zero only when all positive and expected-rejection fixtures behave as registered.

## Evidence boundary

All new execution is HOST. Capacity rows are ANALYTIC from the pinned plan. The page service input uses an existing PHYS reference capture and the page-policy outputs are HOST SIM; no new device operation was run. The sparse files test aggregate extents and boundary handling only. The retained SCO-133 exporter inventory supplies grouped sizes but no offsets, byte order, runtime alignment, access maximums, or lifetimes; those fields remain unresolved.
