"""Download a diverse subset of IGN FLAIR (0.2 m, 19 land-cover classes, Licence Ouverte 2.0) with resume."""
import os
import time
import urllib.request

OUT = r"D:\geoai\bank\flair"
BASE = "https://huggingface.co/datasets/IGNF/FLAIR-1-2/resolve/main/data/"
FILES = ["train-val/" + n for n in (
    "D034_2021.zip", "D030_2021.zip", "D013_2020.zip", "D066_2021.zip", "D006_2020.zip",
    "D031_2019.zip", "D033_2021.zip", "D044_2020.zip", "D049_2020.zip")]
FILES += ["flair%231-test/D075_2021.zip", "flair%231-test/D012_2019.zip"]
FILES.insert(1, "flair%231-test/D075_2021.zip")
os.makedirs(OUT, exist_ok=True)

for f in dict.fromkeys(FILES):
    name = f.split("/")[-1]
    split = "test" if "test" in f else "train"
    dst = os.path.join(OUT, split + "_" + name)
    if os.path.exists(dst):
        print("have", dst, flush=True)
        continue
    part = dst + ".part"
    for attempt in range(20):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(BASE + f, headers={"Range": "bytes=%d-" % done} if done else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if done and r.status == 206 else "wb"
                total = int(r.headers.get("Content-Length", 0)) + (done if mode == "ab" else 0)
                with open(part, mode) as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
            if total and os.path.getsize(part) < total:
                raise IOError("short read")
            os.rename(part, dst)
            print("done", dst, os.path.getsize(dst) // 1000000, "MB", flush=True)
            break
        except Exception as e:
            print("retry", name, attempt, e, flush=True)
            time.sleep(20)
print("ALL DONE", flush=True)
