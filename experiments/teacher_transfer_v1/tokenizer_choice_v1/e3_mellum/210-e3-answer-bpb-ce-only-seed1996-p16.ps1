# GPU0_QUEUE_NEED_BYTES=134217728
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
& 'E:\Tensor64\e3-mellum-v1\answer-bpb-extended-code\score_e3_extended.ps1' -TrainerJob '180-e3-ce-only-seed1996-p16' -TrainerQueue 'gpu0' -Checkpoint 'E:\Tensor64\e3-mellum-v1\train-ce-only-seed1996-p16\final.pt' -Arm 'p16' -OutputName 'ce-only-seed1996-p16'
exit 0
