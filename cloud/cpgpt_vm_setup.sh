#!/usr/bin/env bash
# VM-side, idempotent: python venv + CpGPT from PyPI + CpGPT-100M ("large") weights/config/vocab and
# the human dependencies bundle from Hugging Face (lucascamillomd/cpgpt-models, cpgpt-human-dependencies).
# Writes ~/cpgpt/SETUP_OK when complete.
set -euo pipefail
mkdir -p ~/cpgpt && cd ~/cpgpt
[ -f SETUP_OK ] && { echo "setup already done"; exit 0; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
python3 -c 'import ensurepip' 2>/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv)
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q CpGPT pyarrow scipy requests
.venv/bin/pip freeze | grep -i -E '^(cpgpt|torch|lightning|huggingface|numpy|pandas|pyarrow)' | tee versions.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
.venv/bin/python - <<'PY'
from cpgpt import download_cpgpt
r = download_cpgpt(model="large", species="human", local_dir="/home/" + __import__("getpass").getuser() + "/cpgpt/dependencies")
print(r)
PY
du -sh dependencies/* || true
touch SETUP_OK
