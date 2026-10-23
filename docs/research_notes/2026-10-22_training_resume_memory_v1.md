# Release checkpoint tensors after training resume

2026-10-22 PDT; source-derived bug and MEASURED-HOST-CPU regression, not a WRX memory/throughput measurement.

The training resume path loaded the checkpoint onto the training device, copied weights into the existing model, and retained the checkpoint dictionary for the rest of training. This kept a second model state alive, including with `--reset-optimizer`. On a GPU this adds avoidable device allocations and loading pressure. Checkpoints now load on CPU; model/optimizer restoration handles destination devices, and the temporary checkpoint is released after sampler/RNG/step restoration.

Actual tiny training/resume tests fail on the old code because temporary model tensors survive restoration. Both normal and reset-optimizer resume pass after the fix. Normal resume retains exactly the uninterrupted losses and final parameter tensors. Existing accumulation and training-contract checks also pass:10 tests total,1.39s. Raw red/green logs and investigation notes are private `working/training_panel/resume_memory_20261022/`.

WRX reports the live U-MoE continuation at step26800 from25000 to32629,9735tok/s and21.8h remaining. That is23.6% through the continuation, not82.1%. Retained checkpoint allocations are a candidate contributor to its pressure/slowdown; actual host source, shared-memory behavior, byte counts and a GPU resume smoke must establish the effect. No performance gain is claimed from CPU tests. The live process was not changed. WRX owns checkpoint-safe recovery; replaying the original launcher would overwrite latest with the original upcycle checkpoint, and resetting the optimizer again mid-run would change the experiment.
