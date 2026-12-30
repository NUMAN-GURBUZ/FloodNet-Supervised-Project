#!/bin/bash
# FloodNet - Mac kurulumu (bir kez calistirilir)
set -e
cd "$(dirname "$0")"
echo "== 1/4 uv (Python yoneticisi) kuruluyor =="
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
echo "== 2/4 Python 3.12 kuruluyor =="
uv python install 3.12
echo "== 3/4 Sanal ortam (.venv) ve paketler kuruluyor =="
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt pandas
echo "== 4/4 Iki model yuklenip test ediliyor =="
if [ -f results/checkpoints/best_unet_v2.pth ] && [ -f results/checkpoints/best_deeplabv3plus.pth ]; then
.venv/bin/python - <<'PY'
import numpy as np, torch, streamlit
from src.inference.predictor import FloodNetInferenceEngine
e = FloodNetInferenceEngine()
img = (np.random.rand(512, 512, 3) * 255).astype(np.uint8)
for m in ("U-Net v2", "DeepLabV3+"):
    out = e.predict(img, m)
    print(f"  {m}: OK, cikti boyutu {out.shape}")
print(f"torch {torch.__version__}, streamlit {streamlit.__version__}")
PY
else
  echo "  Model dosyalari bulunamadi, test atlandi."
  echo "  Arayuzde analiz icin modelleri results/checkpoints/ klasorune ekleyin (README, Adim 2)."
fi
echo
echo "KURULUM TAMAM. Calistirmak icin:"
echo "  cd \"$(pwd)\""
echo "  source .venv/bin/activate"
echo "  streamlit run app.py"
