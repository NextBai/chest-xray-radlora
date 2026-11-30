# NIH CXR Inference WebAPP

Rad-DINO LoRA 推論 + Ollama LLM 診斷書生成。學術研究驗證用,非臨床。

## Prerequisites

- Python 3.12+
- CUDA GPU (RTX 5090 recommended)
- Ollama (本地 LLM 後端)
  - Install: https://ollama.ai
  - Pull model: `ollama pull gemma4:26b-a4b-it-qat`
- Model checkpoint: `nih-cxr-model-pack/cache/ckpt/r16_all_aug_g37/best.pt`

## Install

```bash
# Windows
pip install -r requirements_webapp.txt
install_local.bat

# Linux/macOS
pip install -r requirements_webapp.txt
chmod +x install_local.sh
./install_local.sh
```

## Run

```bash
# Development (default)
python webapp/app.py

# Production (with --production flag)
python webapp/app.py --production
```

Access at http://localhost:8080

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `gemma4:26b-a4b-it-qat` | LLM model name |
| `CXR_RAD_DINO_LOCAL` | (auto) | Path to Rad-DINO weights |

## Docker

```bash
docker build -t nih-cxr-webapp .
docker run --gpus all -p 8080:8080 \
  -v cache/:/app/cache \
  nih-cxr-webapp
```

## Architecture

```
webapp/
  app.py               # Flask + SocketIO main
  inference_bridge.py  # Model lazy-load singleton
  llm_service.py       # Ollama integration
  diagnosis_template.py # Taiwan diagnosis certificate
  ollama_resilience.py # Circuit breaker + retry
  ollama_status.py     # Background health check
  config_webapp.py     # All constants
```

## Upload Limits

- Max file size: 16 MB
- Rate limit: 5 requests per minute per IP
- Allowed formats: PNG, JPG, JPEG
