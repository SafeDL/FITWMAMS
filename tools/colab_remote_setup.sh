#!/usr/bin/env bash
set -euo pipefail
# Reusable remote Python 3.10 venv setup for FITWMAMS on Colab L4 / A100.
# Exact version parity with local `conda activate tread` (Python 3.10, PyTorch 2.6.0+cu124, NumPy 1.26.4).
WORK_ROOT="${1:-/content/work/FITWMAMS}"
VENV_DIR="${2:-/content/venv_fitwmams}"
mkdir -p "${WORK_ROOT}" "$(dirname "${VENV_DIR}")"

if [[ ! -e /home/hp/FITWMAMS ]]; then
  mkdir -p /home/hp
  ln -s "${WORK_ROOT}" /home/hp/FITWMAMS
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[SETUP] Creating uv Python 3.10 venv at ${VENV_DIR}..."
  uv venv --python 3.10 "${VENV_DIR}"
fi

echo "[SETUP] Installing pinned PyTorch 2.6.0+cu124 and core deps..."
uv pip install --python "${VENV_DIR}/bin/python" \
  "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" \
  --index-url https://download.pytorch.org/whl/cu124

uv pip install --python "${VENV_DIR}/bin/python" \
  "numpy==1.26.4" \
  "scipy==1.15.3" \
  "pandas==2.3.3" \
  "networkx==3.2.1" \
  "scikit-learn==1.7.2" \
  "matplotlib==3.10.9" \
  "h5py==3.14.0" \
  "pyyaml==6.0.3" \
  "tqdm==4.67.3" \
  "sympy==1.13.1" \
  "numba==0.60.0" \
  "pygame==2.6.1" \
  "cloudpickle==3.1.2" \
  "pillow==12.2.0" \
  "joblib==1.5.3" \
  "pyproj==3.7.1" \
  "fiona==1.10.1" \
  "gymnasium==1.0.0" \
  "opencv-python-headless==4.10.0.84" \
  "omegaconf==2.3.0" \
  "timm==1.0.19" \
  "shapely==2.0.6" \
  "pyquaternion==0.9.9" \
  "geopandas==0.14.4" \
  "pyogrio==0.10.0" \
  "rasterio==1.3.11" \
  "einops==0.8.2" \
  "pytorch-lightning==2.0.1" \
  "torchmetrics==0.11.4" \
  "lightning-utilities==0.11.9" \
  "psutil==7.2.2" \
  "msgpack==1.1.2" \
  "jsonschema==4.25.1" \
  "hydra-core==1.3.2" \
  "casadi==3.8.1" \
  "aiofiles==24.1.0" \
  "aioboto3==15.5.0" \
  "retry==0.9.2" \
  "pyinstrument==5.1.3" \
  "ujson==6.0.0" \
  "pyarrow==19.0.1" \
  "pytest" \
  "requests==2.34.2" \
  "six==1.17.0" \
  "packaging==26.0" \
  "attrs==26.1.0" \
  "protobuf==7.34.1" \
  "grpcio==1.80.0" \
  "UMNN==1.71" \
  "torchdiffeq==0.2.5" \
  "flow_matching==1.0.10" \
  "ray==2.51.2" \
  "typing-extensions"

# Match local conda env where gym==0.17.2 coexists with cloudpickle==3.1.2.
uv pip install --python "${VENV_DIR}/bin/python" --no-deps "gym==0.17.2" "pyglet<=1.5.0,>=1.4.0"

if [[ -d "${WORK_ROOT}/HighwayEnv" ]]; then
  uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${WORK_ROOT}/HighwayEnv"
fi
if [[ -d "${WORK_ROOT}/external_resources/upstream_code/nuplan-devkit" ]]; then
  uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${WORK_ROOT}/external_resources/upstream_code/nuplan-devkit"
fi

echo "[SETUP] Done. Verifying versions..."
"${VENV_DIR}/bin/python" -c "import torch, numpy, pandas, scipy, gymnasium; print('py=', __import__('sys').version.split()[0], 'torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'np=', numpy.__version__, 'pd=', pandas.__version__)"
