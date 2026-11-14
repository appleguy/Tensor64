# teacher19_v2 staging receipt (aggregate; no private content)

Staged on WRX80 T (CPU file writes only; E read-only; v1 recipe/manifest/bytes and existing out/loop/claims untouched; no GPU, training, export, panel or eval command run):
- Source root (exclusive `mkdir`, extracted from `teacher19_v2.src.tar`, files `a-w`): `T/Tensor64/b-vi34-sqresume/code-t19v2-e3d0a609` — 73 files = 69 closure sources (`teacher19_v2.sources`) + 3 package markers (`experiments|scripts|codesign/__init__.py`, so a site-packages `scripts` cannot shadow the tree) + `teacher19_verify_receipt.py`.
- 67 non-overlay files are byte-identical to `E/code` (checked with `sha256sum --check` on E before staging); overlay = accepted `sft_open.py` (b-tox.3.1; train math unchanged vs E 2748eae5) + `sft_exec_record.py`.
- Recipe `T/.../seeds/quality-queue-19-v2/teacher19_v2.sh` sha256 `d1144a9f9d2ec1ca3b045d71b535dc720f3b61a7ba76e3eeb169fbc4f2a9d482`; manifest `teacher19_v2.manifest` sha256 `627c0553a3f25bcb40f54c87046617c0df243c5acf16bd6e38609cc3d3056f37` (73 staged-file pins + the 9 v1 input pins; no `E/code` lines).
- Remote checks (bounded, CPU): staged-file `sha256sum --check` OK; `verify tree` (file set == pins) OK; `imports` of sft_open/sft_exec_record/templates/export_g3_checkpoint/t64cs_hybrid/g3_cuda_qat all resolve under the staged root with `python -P -s` (`experiments`, `scripts`, `codesign` → staged markers); 0 `.pyc` written. Base weights were not re-hashed.
- Unbound (versions only): python 3.12.3, torch 2.14.1+cu126, tokenizers 0.20.3, numpy 1.26.4, CUDA/driver, compile caches, OS libs.
- Not bound: generation lineage / correctness key of the teacher records; historical 15–18 runs.
