param(
  [Parameter(Mandatory=$true)][string]$LlamaCppRoot,
  [Parameter(Mandatory=$true)][string]$GgmlInclude,
  [Parameter(Mandatory=$true)][string]$OutDir
)
$ErrorActionPreference = 'Stop'
$Package = $PSScriptRoot
$Include = Join-Path $LlamaCppRoot 'include'
$Lib = Join-Path $LlamaCppRoot 'lib'
foreach ($Path in @((Join-Path $Include 'llama.h'), (Join-Path $GgmlInclude 'ggml.h'), (Join-Path $GgmlInclude 'ggml-backend.h'), (Join-Path $Lib 'llama.lib'), (Join-Path $Lib 'ggml.lib'), (Join-Path $Lib 'ggml-base.lib'))) {
  if (-not (Test-Path -LiteralPath $Path)) { throw "Required llama.cpp file missing: $Path" }
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Common = @('/nologo','/std:c++17','/EHsc','/O2',"/I$Include",("/I$GgmlInclude"),("/I" + (Join-Path $Package 'src')))
$Libraries = @((Join-Path $Lib 'llama.lib'),(Join-Path $Lib 'ggml.lib'),(Join-Path $Lib 'ggml-base.lib'))
$Targets = @(
  @{ Name='cache_writer'; Sources=@((Join-Path $Package 'src/cache_writer.cpp'),(Join-Path $Package 'src/cache_math.cpp')) },
  @{ Name='teacher_nll_reference'; Sources=@((Join-Path $Package 'src/teacher_nll_reference.cpp')) }
)
foreach ($Target in $Targets) {
  $Exe = Join-Path $OutDir ($Target.Name + '.exe')
  $Args = @($Common) + $Target.Sources + $Libraries + @('/link',("/OUT:$Exe"))
  & cl.exe @Args
  if ($LASTEXITCODE -ne 0) { throw "MSVC failed for $($Target.Name): exit $LASTEXITCODE" }
}
Write-Output "Built cache_writer.exe and teacher_nll_reference.exe under $OutDir"
