"""Copies what the forecast service needs (code, the two deployed models, Dockerfile) into dist/hf-space, ready to
upload as a Hugging Face Docker Space. Run from abc-ml: python tools/build_hf_space.py"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf-space"
FILES = ["Dockerfile", ".dockerignore", "requirements.txt", "service.py", "features.py", "forecast_core.py"]
FOLDERS = ["abcml", "artifacts/models/v2-deploy-synthetic-v3", "artifacts/run-next-day-42"]
README = """---
title: abc-ml forecast
sdk: docker
app_port: 7860
pinned: false
---

Dịch vụ dự báo bán hàng của AI Business Copilot. Mọi API dự báo cần header `X-Forecast-Token`; `GET /health` cho biết
model đã sẵn sàng chưa.
"""

for name in FOLDERS:
    if not (ROOT / name / "metadata.json").exists() and name != "abcml":
        raise SystemExit(f"Missing model {name}: train it as README.md describes.")
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
for name in FILES:
    shutil.copy2(ROOT / name, OUT / name)
for name in FOLDERS:
    shutil.copytree(ROOT / name, OUT / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(OUT / "README.md").write_text(README, encoding="utf-8")
size = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
print(f"Built {OUT} ({size / 1e6:.1f} MB)")
