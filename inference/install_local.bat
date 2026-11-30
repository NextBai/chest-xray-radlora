@echo off
REM Install nih_cxr_model from canonical source (editable mode)
REM Points to CXR/NIH/ as the single source of truth
echo Installing nih_cxr_model from canonical CXR/NIH...
pip install -e "%~dp0..\..\CXR\NIH"
echo Done. nih_cxr_model is now importable.
