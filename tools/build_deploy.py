"""Copies what the forecast service needs (code, the two deployed models, Dockerfile) into dist/deploy, the working
copy of the deploy repository the host (Render) builds from. Its .git folder is kept, so commit and push afterwards.
Run from abc-ml: python tools/build_deploy.py"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "deploy"
FILES = ["Dockerfile", ".dockerignore", "requirements.txt", "service.py", "features.py", "forecast_core.py"]
FOLDERS = ["abcml", "artifacts/models/v2-deploy-synthetic-v3-yearly", "artifacts/run-next-day-42"]
README = """# abc-ml forecast (bản deploy)

Dịch vụ dự báo bán hàng của AI Business Copilot, build sẵn từ repo `abc-ai-service` bằng `tools/build_deploy.py`
(code + hai model đang dùng + `Dockerfile`). Không sửa trực tiếp ở đây: sửa ở `abc-ai-service`, build lại rồi đẩy lên.

- Host chạy `Dockerfile`, đặt secret `FORECAST_API_TOKEN`; cổng đọc từ biến `PORT` (mặc định 7860).
- Mọi API dự báo cần header `X-Forecast-Token`; `GET /health` cho biết model đã sẵn sàng chưa.
"""
# The service checks each model file's checksum, so git must keep the bytes as they are (no CRLF/LF conversion).
GITATTRIBUTES = "* -text\n"

for name in FOLDERS:
    if not (ROOT / name / "metadata.json").exists() and name != "abcml":
        raise SystemExit(f"Missing model {name}: train it as README.md describes.")
OUT.mkdir(parents=True, exist_ok=True)
for path in OUT.iterdir():
    if path.name != ".git":
        shutil.rmtree(path) if path.is_dir() else path.unlink()
for name in FILES:
    shutil.copy2(ROOT / name, OUT / name)
for name in FOLDERS:
    shutil.copytree(ROOT / name, OUT / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(OUT / "README.md").write_text(README, encoding="utf-8")
(OUT / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
size = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file() and ".git" not in path.parts)
print(f"Built {OUT} ({size / 1e6:.1f} MB)")
