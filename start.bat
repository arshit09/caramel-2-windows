@echo off
setlocal
title Caramel-2
cd /d "%~dp0"

echo.
echo   Caramel-2, offline text to speech
echo   ---------------------------------
echo.

rem Keep downloaded packages next to the project, not on a full C: drive
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%~dp0.uv-cache"

rem 1. uv, which installs Python and the packages
where uv >nul 2>nul
if errorlevel 1 if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo Installing uv, the Python package manager from astral.sh...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
    echo Could not install uv. See https://docs.astral.sh/uv/ and run this file again.
    goto :fail
)

rem 2. Python 3.12 in .venv (made again if the folder was moved or Python was removed)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "pass" >nul 2>nul
    if errorlevel 1 (
        echo The Python environment is broken. Making it again...
        rmdir /s /q .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment...
    uv venv --python 3.12 .venv
    if errorlevel 1 goto :fail
)

rem 3. Packages: PyTorch with CUDA when there is an NVIDIA GPU, else for the CPU
set "TORCH=cpu"
where nvidia-smi >nul 2>nul
if not errorlevel 1 set "TORCH=cu128"
(type requirements.txt & echo torch-backend=%TORCH%) > ".venv\wanted.txt"
fc /b ".venv\wanted.txt" ".venv\installed.txt" >nul 2>nul
if errorlevel 1 (
    echo Installing packages for %TORCH%. The first time this downloads about 3 GB...
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt --torch-backend=%TORCH%
    if errorlevel 1 goto :fail
    copy /y ".venv\wanted.txt" ".venv\installed.txt" >nul
)

rem 4. The model, about 2.4 GB from Hugging Face
set "NEED_MODEL="
for %%f in (config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors) do (
    if not exist "weights\%%f" set "NEED_MODEL=1"
)
if defined NEED_MODEL (
    echo Downloading the Caramel-2 model, about 2.4 GB...
    .venv\Scripts\hf.exe download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
    if errorlevel 1 goto :fail
)

rem 5. The web page
echo.
echo Starting. The page opens in your browser and is ready once the model has loaded.
echo Keep this window open while you use Caramel-2. Close it to stop.
echo.
.venv\Scripts\python.exe web.py --open %*
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo Something went wrong. Read the message above, then press any key to close.
pause >nul
exit /b 1
