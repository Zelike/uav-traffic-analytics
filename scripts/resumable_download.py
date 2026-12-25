import shutil
import sys
import time
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


def fetch(url: str, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    while True:
        done = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, part.open("ab") as f:
                total = int(r.headers.get("Content-Range", "0/0").split("/")[-1]) or None
                got = 0
                while True:
                    data = r.read(CHUNK)
                    if not data:
                        break
                    f.write(data)
                    got += len(data)
                    if got % (50 << 20) < CHUNK:
                        size = part.stat().st_size
                        print(f"{size / 2**20:.0f} MB" + (f" / {total / 2**20:.0f} MB" if total else ""), flush=True)
            if total and part.stat().st_size >= total:
                shutil.move(str(part), str(dest))
                print(f"完成 {dest}")
                return
        except Exception as e:
            print(f"中断，已下载 {part.stat().st_size / 2**20:.0f} MB，5 秒后续传：{e}", flush=True)
            time.sleep(5)


if __name__ == "__main__":
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    fetch(sys.argv[1], Path(sys.argv[2]))
