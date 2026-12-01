$ErrorActionPreference='Stop'
$sha=(Get-FileHash -LiteralPath 'E:\Tensor64\sco139\admission_v2.json' -Algorithm SHA256).Hash.ToLowerInvariant()
if($sha -ne '4eef32169dbb864e84b9025e5d69f277beff1a0b494717c4a2e1ccae7dae8bfc'){throw 'Admission v2 transfer hash mismatch'}
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'E:\Tensor64\sco139\ceo_teacher_supervisor_v2.py'
exit $LASTEXITCODE
