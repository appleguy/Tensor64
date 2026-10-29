$ErrorActionPreference='Stop'
$sha=(Get-FileHash -LiteralPath 'E:\Tensor64\sco139\admission.json' -Algorithm SHA256).Hash.ToLowerInvariant()
if($sha -ne 'c2cee630140b93e6f929ddce90b95b62113c6a9c803f5964092d4e8454af7c78'){throw 'Admission transfer hash mismatch'}
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'E:\Tensor64\sco139\ceo_teacher_supervisor.py'
exit $LASTEXITCODE
