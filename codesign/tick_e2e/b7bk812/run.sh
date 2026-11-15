# usage: run.sh <p|t> <tag>
R=/Volumes/NVM/Tensor64-Private/working/b-7bk812
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py --build $R/$1/build/g5l2 --verify-rom /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/sd_verify_build/sd_file_verify.z64 --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin --bank-sha256 ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc --expected /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/abi_oracle/seed2-prediction.txt --output /Volumes/NVM/Tensor64-Private/results/b-7bk812-pi-rsp-overlap/raw-$2-$1 --verify-timeout 1200 --wait-timeout 3600 --hold-timeout 3600; echo RUN-EXIT $?
