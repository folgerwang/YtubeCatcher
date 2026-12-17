@echo off
rem Optional: installs PyTorch (CUDA when an NVIDIA GPU is present) + NumPy for ClearZoom, the
rem Real-ESRGAN upscaler. Installed app: goes into its own Python (runtime\). From source: run run.bat
rem once first so the .venv exists. The ~3 GB download is one time; the upscaling model itself
rem (17-64 MB) is fetched on the first ClearZoom export and kept in the models\ folder.
rem Already installed the BGM filter (install_vocals.bat)? Then PyTorch is there and this is quick.
setlocal
cd /d "%~dp0"
if exist "runtime\python.exe" (
    set PY="runtime\python.exe" -m pip --no-warn-script-location
    set PYX="runtime\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set PY=".venv\Scripts\python.exe" -m pip
    set PYX=".venv\Scripts\python.exe"
) else (
    echo Run run.bat first.
    pause
    exit /b 1
)

%PYX% -c "import torch" 2>nul
if not errorlevel 1 goto numpy
where nvidia-smi >nul 2>nul
if errorlevel 1 goto cpu
echo NVIDIA GPU detected - installing CUDA build of PyTorch...
%PY% install torch --index-url https://download.pytorch.org/whl/cu128
goto numpy
:cpu
echo No NVIDIA GPU found - installing CPU build of PyTorch (ClearZoom will be slow)...
%PY% install torch
:numpy
%PY% install numpy safetensors transformers soundfile
%PYX% -c "import torch, numpy, safetensors, transformers; print('ClearZoom / Slow-Mo / AI BGM engine OK - CUDA available:', torch.cuda.is_available())"
echo Done. Press Extract again in YtubeCatcher.
pause
