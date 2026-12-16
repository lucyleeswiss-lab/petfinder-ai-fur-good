#!/usr/bin/env python3
"""Resumable chunked download of the PetFinder.my - AI Fur Good competition archive.

Kaggle's download-all endpoint works but a single response is capped at 512 MiB in
this environment, so the archive is fetched with HTTP Range requests in 256 MiB
chunks and appended until complete.
"""
import os
import re
import subprocess
import sys
import time

URL = "https://www.kaggle.com/api/v1/competitions/data/download-all/petfinder-ai-fur-good"
OUT = "petfinder-ai-fur-good.zip"
CHUNK = 256 * 1024 * 1024
TOK = os.environ["KAGGLE_API_TOKEN"]


def total_size():
    r = subprocess.run(
        ["curl", "-s", "-L", "-m", "60", "-H", "Authorization: Bearer " + TOK,
         "-r", "0-0", "-D", "-", "-o", "/dev/null", URL],
        capture_output=True, text=True)
    m = re.search(r"Content-Range:\s*bytes 0-0/(\d+)", r.stdout, re.I)
    return int(m.group(1)) if m else None


def main():
    total = total_size()
    if not total:
        print("could not read total size")
        return 1
    print("total %.1f MB" % (total / 1e6), flush=True)
    while True:
        have = os.path.getsize(OUT) if os.path.exists(OUT) else 0
        if have >= total:
            break
        end = min(have + CHUNK - 1, total - 1)
        tmp = OUT + ".part"
        r = subprocess.run(
            ["curl", "-s", "-L", "-m", "280", "-H", "Authorization: Bearer " + TOK,
             "-r", "%d-%d" % (have, end), "-o", tmp, "-w", "%{http_code} %{size_download}", URL],
            capture_output=True, text=True)
        code, size = (r.stdout.split() + ["0", "0"])[:2]
        got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        with open(OUT, "ab") as f, open(tmp, "rb") as p:
            while True:
                b = p.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.remove(tmp)
        have2 = os.path.getsize(OUT)
        print("http=%s expected=%d got=%d now=%d (%.1f%%)"
              % (code, end - have + 1, got, have2, 100.0 * have2 / total), flush=True)
        if got == 0:
            print("no bytes returned; stopping")
            return 1
        time.sleep(1)
    print("done: %d bytes" % os.path.getsize(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
