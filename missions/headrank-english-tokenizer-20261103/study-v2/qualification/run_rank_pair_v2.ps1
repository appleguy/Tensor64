param(
 [ValidateSet('preflight','execute')][string]$Mode = 'preflight',
 [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag = 'v1'
)
$ErrorActionPreference = 'Stop'
$repo = '\\10.77.0.2\NVM\AI_Coding_Projects\Tensor64'
$rel = 'missions\headrank-english-tokenizer-20261103\study-v2\qualification'
$launch = "F:\Tensor64\teacher_candidates\sco513-rankpair-v2-20261103-$Mode-$RunTag"
if (Test-Path -LiteralPath $launch) { throw 'Create-only launch: choose a new RunTag after inspecting prior result' }
New-Item -ItemType Directory -Path $launch | Out-Null
$python = 'C:\Users\Tech\AppData\Local\Programs\Python\Python312\python.exe'
$entry = 'F:\Tensor64\teacher_candidates\sco513-rank-lifecycle-tests-20261103-v1\missions\headrank-english-tokenizer-20261103\study-v2\qualification\rank_pair_v2.py'
$scored = 'F:\Tensor64\teacher_candidates\t64-sco396-gpu1-source-aligned-train-20261103-run03'
$student = 'F:\Tensor64\teacher_candidates\SCO513_MELLUM16K_cd8250ba_20261103T1916Z.tokenizer.json'
$map = 'F:\Tensor64\teacher_candidates\t64-sco396-mellum-student258-20261103-run01\STUDENT16K_FIRSTBYTE_EVENT_MAP_PRIVATE.u16le'
$argv = @('-B', $entry, '--repo', $repo, '--source-manifest', (Join-Path $repo "$rel\SOURCE_PINS_v2.json"),
 '--scored', (Join-Path $scored 'TRAIN_ALIGNED_REAL_TEACHER_EVENTS_PRIVATE.json'),
 '--scored-summary', (Join-Path $scored 'TRAIN_TEACHER_SCORING_AGGREGATE.json'),
 '--student', $student, '--student-map', $map, '--gpu', '1', '--out', (Join-Path $launch 'result'))
if ($Mode -eq 'execute') { $argv += '--execute' }
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = 'F:\Tensor64\teacher_candidates\t64-tokenizer-lab-env-v1\Lib\site-packages'
& $python @argv 1> (Join-Path $launch 'stdout.txt') 2> (Join-Path $launch 'stderr.txt')
$code = $LASTEXITCODE
# Native child has returned before recovery is considered. The reaper checks its
# PID is dead, source pins, expected holder and fresh canonical device admission.
$receiptPath = Join-Path $launch 'result\RUN_RECEIPT.json'
if ($Mode -eq 'execute' -and (Test-Path -LiteralPath $receiptPath)) {
  $receipt = Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
  if ($receipt.lease_holder) {
    $reaper = Join-Path (Split-Path $entry) 'post_exit_release_v2.py'
    & $python -B $reaper --run-out (Join-Path $launch 'result') --release 1> (Join-Path $launch 'post-exit.stdout.txt') 2> (Join-Path $launch 'post-exit.stderr.txt')
    if ($LASTEXITCODE -ne 0) {
      Get-Content -LiteralPath (Join-Path $launch 'post-exit.stderr.txt') -Tail 10
      if ($code -eq 0) { $code = 1 }
    }
  }
}
Get-Content -LiteralPath (Join-Path $launch 'stdout.txt') -Tail 12
if ($code -ne 0) { Get-Content -LiteralPath (Join-Path $launch 'stderr.txt') -Tail 18 }
[ordered]@{schema='sco513-rankpair-launch-exit-v1'; mode=$Mode; exit_code=$code; root=$launch; finished_at_utc=[DateTime]::UtcNow.ToString('o'); stdout_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $launch 'stdout.txt')).Hash.ToLower(); stderr_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $launch 'stderr.txt')).Hash.ToLower()} | ConvertTo-Json
exit $code
