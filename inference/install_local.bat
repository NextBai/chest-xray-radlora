@echo off
REM 展示側依賴安裝 / install demo dependencies (Windows)
REM
REM 本倉採單倉佈局：推論核心就是倉庫根的 infer.py + src/，
REM inference_bridge.py 會把它們加進 sys.path，因此不需要把訓練側做成
REM editable install（舊版指向研究工作目錄的 ..\..\CXR\NIH，在公開版佈局下
REM 不存在、且倉庫根無 packaging 檔，會直接失敗）。
REM
REM 用法 / usage:  cd inference && install_local.bat
setlocal
set SCRIPT_DIR=%~dp0

echo [1/2] pip install -r requirements_webapp.txt
python -m pip install -r "%SCRIPT_DIR%requirements_webapp.txt"
if errorlevel 1 goto :fail

echo [2/2] 檢查推論核心是否可解析 / resolve inference core
python -c "import sys,pathlib,importlib.util; sys.path.insert(0, str(pathlib.Path(r'%SCRIPT_DIR%')/'webapp')); from config_webapp import REPO; print('  repo root resolved ->', REPO); print('  infer.py present   ->', (REPO/'infer.py').is_file()); print('  torch importable   ->', importlib.util.find_spec('torch') is not None)"
if errorlevel 1 goto :fail

echo Done. 啟動 / run: python webapp\app.py  (需 CUDA GPU + 本地 Ollama；測試免 GPU)
exit /b 0

:fail
echo ERROR: 安裝或檢查失敗，請確認已在虛擬環境內執行 python -m pip。
exit /b 1
