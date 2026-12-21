@echo off
cd /d "%~dp0"
set MKL_THREADING_LAYER=SEQUENTIAL
for %%s in (0 1) do (
 set VIDEO_ONLY=%%s
 python -B -X utf8 collect.py normal || exit /b 1
 python -B -X utf8 predict.py || exit /b 1
 python -B -X utf8 collect.py mask || exit /b 1
 python -B -X utf8 collect.py shuffle || exit /b 1
 for %%f in (stop summary bench publish audit_v3) do python -B -X utf8 %%f.py || exit /b 1
)
