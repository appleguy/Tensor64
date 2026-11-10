# GPU0 FIFO queue

To enqueue, atomically copy one `NNN-name.ps1` into `E:\Tensor64\gpu0-queue\pending\` (copy under a non-`.ps1` temporary name, then rename). Each job must set `CUDA_VISIBLE_DEVICES=0`, write only its own outputs, exit nonzero on failure, and declare a single `# GPU0_QUEUE_NEED_BYTES=<integer>` line within its first ten lines. The declared bytes are additional E: writes; the runner reserves another 20 GiB.

The scheduled single-instance runner checks GPU0 idle three times 20 seconds apart, checks free space at each sample, and runs the lowest numeric job. It records a transcript and `.exitcode` beside the job in `done` or `failed`. A leftover job in `running` stops the queue for manual recovery; never blindly retry it. The queue is cooperative: other GPU users must use it too to avoid admission races.
