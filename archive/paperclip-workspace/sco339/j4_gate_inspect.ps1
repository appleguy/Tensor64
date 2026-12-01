$p='F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py'
Select-String -LiteralPath $p -Pattern 'def lease_update|def admission_recheck_gpu|def compute_users|def admission\(' -Context 0,36 | ForEach-Object {$_.ToString();$_.Context.PostContext}
