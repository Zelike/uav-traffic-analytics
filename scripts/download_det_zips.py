from pathlib import Path

from ultralytics.utils import ASSETS_URL
from ultralytics.utils.downloads import download

root = Path(__file__).resolve().parents[1]
out = root / "data" / "visdrone_raw"
out.mkdir(parents=True, exist_ok=True)
urls = [f"{ASSETS_URL}/VisDrone2019-DET-train.zip", f"{ASSETS_URL}/VisDrone2019-DET-val.zip"]
paths = download(urls, dir=str(out), threads=8, unzip=False)
print("done", [Path(p).stat().st_size for p in paths])
