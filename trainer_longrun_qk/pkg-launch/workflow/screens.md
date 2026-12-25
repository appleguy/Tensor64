# 3070 screen recipe

Use `workflow/screens.smk` to prepare fresh matched RTX 3070 screens on CPU. It replaces one-off `mk_*.py` arm and `next.json` authoring. It does not train, launch, submit, score, write MLflow or copy data; the operator owns all launches.

The declarative configuration supplies one adopted current 3070 arm folder (`base`) and the screens to prepare. Paths in the configuration are absolute or relative to the Snakemake working directory, which is also the screen root for `code-dir`.

```json
{
  "base": "/path/to/adopted-current-3070-arm",
  "revision": "e348e69da30cf674e6436ef0f6e81c2141caf260",
  "code_dir": "code",
  "screens": {
    "ctl64": {
      "shape": "cur",
      "role": "control",
      "comparison": "wide-gate-4096"
    },
    "w64x256-gate": {
      "shape": "wide",
      "role": "treatment",
      "comparison": "wide-gate-4096",
      "control": "ctl64"
    }
  }
}
```

`screens` is a mapping of screen folder names. Each entry requires `shape` (`cur` is 128x128 top 16 ungated; `wide` is 64x256 top 8 with a fresh head gate), `role` (`control` or `treatment`), `comparison`, and a `code_dir` either on the entry or at the top level. `code_dir` is a relative POSIX path from the screen root, written verbatim to the screen's `code-dir`. A treatment requires either `control` naming a declared control screen (use that prepared control's recipe `run_id`) or an explicit `control_arm_id` for an approved existing control. If both are supplied they must agree. A control names no control. `revision` is the full lowercase Git object ID of the staged trainer/graph source; use `e348e69da` or newer because the train code must read `T64_RAGGED_LAYOUT=compact`.

Run from a fresh screen root:

```sh
snakemake -s "$PKG/workflow/screens.smk" --directory "$ROOT" --configfile "$SCREENS" --cores 1 -n
snakemake prepare -s "$PKG/workflow/screens.smk" --directory "$ROOT" --configfile "$SCREENS" --cores 1
```

On arm64 macOS add `--scheduler greedy`. This writes only new screen outputs under `$ROOT`; it never modifies `base`. Creating a control screen prepares its arm and `next.json`, not a training run.

## Per-screen outputs

Each screen folder `NAME/` contains:

| File | Content |
|---|---|
| `arm/model.keras.json` | Base graph bytes, preserved byte-for-byte. |
| `arm/resolved.json` | Fresh recipe with a new deterministic `run_id`; verified with `check_arm`. |
| `next.json` | Operator input: `env`, `looks` (`[2048, 4096]`), `stop` (`4096`), `parent_step` (`null`), `role`, `comparison`, and for a treatment `control_arm_id`. |
| `next.sha256` | `zhash` digest of `next.json` in `sha256sum` format, `<digest>  next.json`. |
| `run_id` | The 64-character recipe `run_id` plus newline. |
| `code-dir` | The configured relative code directory plus newline. |

## Field mappings

The base is checked with `training.identity.check_arm` first. Its graph bytes, `arm`, `graph_sha`, `data_sha`, `data` (except `micro_rows`), `optimizer`, `execution`, `outputs`, `seed` and update horizon (`updates`) are inherited. The base must have an update horizon of at least 4096. The recipe sets `commit` and `model.commit` to `revision`; if the base model tag was the diagnostic `profile`, it becomes `screen`.

Diagnostic profile records, lineage, continuation and old screen declarations are dropped from `resolved.json`: `profile`, `lineage`, `continuation`, `study`, `role`, `comparison`, `control_run_id`, `control_arm_id`, `looks`, `stop`, `parent_*`, `diagnostic` and `diagnostics`. In particular, no `profile` key is written, so the MLflow hook records stages as `train2048` and `train4096`, not `profile`.

Environment flags from `SHAPES` and the 3070 window are set uniformly: `T64_MICRO_ROWS=8` and `data.micro_rows=8`, `T64_ENGRAM_O3_BITS=20`, `T64_ROWADAM_COMPACT=1`, and `T64_RAGGED_LAYOUT=compact` for both screens. Shape fields are `T64_EXPERTS`, `T64_EXPERT_HIDDEN`, `T64_HYBRID_SHARED`, `T64_TOPK` and `T64_EXPERT_GAIN`; `wide` also gets `T64_ATTN_GATE=head` and `T64_ATTN_GATE_START=fresh`, while `cur` has no gate keys. Gate, layout, FP32 Muon, RowAdam, `T64S_*` and `TENSOR64_*` keys are cleared from the base before those settings are applied, so an old diagnostic value does not leak. Other adopted speed flags (such as compiled visits, tuned ragged tiles, cached BF16 expert weights, prefetch and fast Muon) and the base data, schedule, seed and horizon stay in place.

`run_id_of` is recomputed after all changes and written only then. `next.json`'s `env` is the resolved environment. `next.json` deliberately has no `control_run_id`: a single 32-character MLflow ID cannot cover both stops. For a treatment, `control_arm_id` is the matching 64-character control recipe `run_id` (explicit for an approved existing control, or the prepared control's `run_id`); the operator resolves `control_arm_id` plus each stop into that stage's distinct 32-character finished MLflow run ID as `TENSOR64_CONTROL_RUN_ID`. Never substitute a logical recipe ID for a stage MLflow ID in `control_run_id`. `next.json` has no parent and no promotion from 4,096 to 16,384; extension uses the operator's existing real parent with trace and checkpoint.

## Verification limits

The workflow requires `zhash` on `PATH` for `next.sha256` and the package's file-digest helper. It was checked on CPU with tiny fixtures only: tiny arm preparation, `check_arm`, deterministic reruns, `next.sha256`, explicit and prepared `control_arm_id`, and a Snakemake dry run and `prepare` run (Snakemake 9.16.3). No production data, trainer imports, GPU steps, launches, MLflow writes, host checks or actual revision ancestry checks were performed. The caller must stage code `e348e69da` or newer in `code-dir` and keep the base's matched data and graph binding intact.

Author · tensor64-lead lane (localai/ds4) · session ses_d515c1586ffeHJFvxibBsI0noc
