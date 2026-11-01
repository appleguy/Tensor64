# CUDA 13.4.3 isolated WRX GPU1 qualification (2026-11-01)

**Result:** versioned CUDA 13.4.3 MSVC/nvcc SM89 build and real GPU1 CUDA device smoke **PASS**. This is **not** a whole-model FP8 qualification, a speedup result, or a production Maya cutover.

## Native source and evidence

- Official NVIDIA 13.4.3 component SDK was SHA-verified and assembled at 'F:\Tensor64-TeacherEval\CUDA1343-20261101\cuda-13.4.3-isolated-v2', with receipt SHA256 'af2ec64ab1f385d229a196251badb14178394bfe10ab5ab83f2a83f404aa6b7e'. nvcc reports 13.4.92, MSVC 14.44, targeting **only sm_89**. The runtime DLL actually resides under 'bin\x64\cudart64_13.dll'.
- 'cuda1343_smoke.cu' and 'build_smoke.cmd' compile and link an isolated executable without changing global PATH/CUDA_PATH. Host-only execution passed, exit 0.
- Device execution via the existing SCO-301 admitted-receipt interface returned 'SM89 cuBLAS=130800 BF16->FP8: 1.500000', with exit 0, no stderr, no model loaded, no quantization. This is a one-element BF16-to-E4M3 conversion test, **not** a BF16 or FP8 throughput comparison.
- GPU1 physical UUID 'GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9' was CAS leased exclusively for 'SCO-301-CUDA1343-SM89-SMOKE-GPU1-20261101-02', admitted at 2026-11-01T21:53:47Z; supervisor and child both exited 0. Shared canonical lease readback showed 'free' at 2026-11-01T21:54:01Z. GPU1 returned to 65 MiB and 0% utilization; GPU0 DeepSeek remained at 22,554 MiB and 99% utilization.
- Exact device aggregate receipt here 'cuda_device_smoke_receipt.json' SHA256 'dda94d2a96d4369bb24108aa511e98e6227eefc73777460c417f10eb76bab62b'. Full original admission, sequence and raw evidence stay **private on WRX** under 'SMOKE1343-20261101-02':
  - 'WRX_ADMITTED_LAUNCH.json' SHA256 '523d8a4330625e6ef717d8e9398e93846f2233706487f0a99fdf71a0d5de5db4'
  - 'WRX_ADMISSION_CAPTURE.json' SHA256 'e3ef9b0490c4bbf166d55e7ed991fa39e75461a41842ee405fffadfb8f20a281'
  - 'SEQUENCE_EXIT.json' SHA256 '7fb135ae43fbb2e7fe1542df92b9735b888cb98c4ef2f0bf789ee2674e47ba7a'

## Policy drift and v11 recovery

An initial v10 attempt stopped **before any lease or GPU execution** with 'policy hash changed'. The original supervisor pinned 'a3923631af1d06bfb74c9e26f629421451b61c030942949bb55fe0ffe9be9f79' but a separately updated live policy read 'ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105'. Do **not** restore the old policy to make the test run.

The isolated v11 supervisor and receipt module contain exactly one expected-policy-SHA replacement and one linked producer-SHA replacement; the v11 in-process receipt gate contains exactly one expected-policy-SHA replacement. All original v10 copies, Maya source and live policy are retained unchanged. 'policy_repin_receipt.json' SHA256 '6c944c8fd6546121a5715be3f700d2c90d37914d8418bb3f48b1a734c6244a0e'. 'test_cuda1343_smoke_manifest.py' verifies these replacements and the aggregate device result without accessing GPUs.

Fresh WHEA ID17 warnings observed during this session described *corrected* PCIe errors on a Broadcom/LSI controller (VEN_1000&DEV_C010); the existing supervisor's fatal NVIDIA/WHEA event predicate remained unchanged and the admitted event query returned zero non-dispositioned fatal events. Do not generalize this to a host-wide hardware health guarantee.

## Follow-up and retention

Keep CUDA 12.9 and live DeepSeek/Maya on GPU0; no driver/toolkit system installation, Maya build/restart or global environment mutation is implied. Before a full-model or Maya comparison, coordinate SCO-368 and SCO-388, preserve the dirty checkout, and confirm a safe model-owner cutover window. Perform exact source, accuracy, speed and rollback tests. Keep raw private WRX receipts and original binaries at least through **2026-11-30**; retire private test roots only after the Mission's evidence retention requirements are satisfied.

For teacher target production, source approval is still score-only C1; Q8+ or BF16 post-trained teachers only. This smoke does not authorize student training or certify model teacher fidelity.
