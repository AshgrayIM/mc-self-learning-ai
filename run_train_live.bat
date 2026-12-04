@echo off
setlocal
set "PATH=C:\Program Files\Git\bin;%PATH%"
set "CONDA_EXE=%USERPROFILE%\miniforge3\Scripts\conda.exe"
if not exist "%CONDA_EXE%" (
    echo [ERROR] Miniforge3 conda.exe not found at %CONDA_EXE%
    exit /b 1
)
"%CONDA_EXE%" run --no-capture-output -n mc-ai python train.py --live-view --live-port 8080 %*
endlocal
