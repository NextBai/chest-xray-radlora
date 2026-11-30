@echo off
REM NIH ChestX-ray14 — dependency install (global Python, NO venv, NO xformers)
REM RTX 5090 Blackwell sm_120: torch 2.11.0+cu128 already installed globally.
REM Run once. Do NOT install xformers (force-downgrades torch).

echo Installing NIH ChestX-ray14 dependencies (global)...

pip install --upgrade pip
pip install pandas opencv-python scikit-learn
pip install transformers timm

REM MedSAM lung-mask path (OPTIONAL, OFF by default) — uncomment to enable:
REM pip install monai segment-anything

python -c "import torch; assert torch.cuda.get_device_capability()==(12,0), 'expected sm_120'; print('sm_120 OK, bf16:', torch.cuda.is_bf16_supported())"

echo Done.
python -c "import torch,torchvision,transformers,timm,pandas,cv2,sklearn,numpy; print('torch',torch.__version__); print('all imports OK')"
