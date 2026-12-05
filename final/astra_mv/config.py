from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHAPES = ('round','square','d_flat','keyed','dual')
MULTIVIEW_MODEL_PATH = ROOT/'models/fa_multiview.pt'
EXTERNAL_PYTHON_PATH = str(ROOT/'.venv_perception/bin/python')
ISAAC_TORCH_DIR = ''
