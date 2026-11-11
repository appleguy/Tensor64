# GPU0_QUEUE_NEED_BYTES=134217728
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
& 'E:\Tensor64\e3-mellum-v1\answer-bpb-extended-code\score_e3_extended.ps1' -TrainerJob '193-e3-seed2003-c16' -TrainerQueue 'gpu0' -Checkpoint 'C:\Tensor64\e3-mellum-v1\train-seed2003-c16\final.pt' -Arm 'c16' -OutputName 'seed2003-c16'
exit 0
