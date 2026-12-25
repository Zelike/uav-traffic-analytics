import sys
from pathlib import Path

from ultralytics.utils.downloads import download

url = "https://drive.google.com/uc?id=1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
out.mkdir(parents=True, exist_ok=True)
download(url, dir=str(out), unzip=True)
print("done")
