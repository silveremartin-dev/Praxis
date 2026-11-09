import os
import sys
import time
import urllib.request

URL = "https://huggingface.co/Leo-TX/hamer/resolve/main/hamer.ckpt"
DEST = "models/hamer/hamer.ckpt"
DEST_PART = "models/hamer/hamer.ckpt.part"

os.makedirs("models/hamer", exist_ok=True)

if os.path.exists(DEST):
    size_mb = os.path.getsize(DEST) / (1024 * 1024)
    print(f"HaMeR checkpoint already exists: {DEST} ({size_mb:.2f} MB)")
    sys.exit(0)

existing_size = os.path.getsize(DEST_PART) if os.path.exists(DEST_PART) else 0

req = urllib.request.Request(URL)
if existing_size > 0:
    req.headers["Range"] = f"bytes={existing_size}-"
    print(f"Resuming download from byte {existing_size} ({existing_size / 1024 / 1024:.2f} MB)...")
else:
    print(f"Starting download of {URL}...")

mode = "ab" if existing_size > 0 else "wb"
t0 = time.time()
last_report = t0
downloaded = existing_size

with urllib.request.urlopen(req, timeout=30) as resp:
    total_len = resp.headers.get("Content-Length")
    total_size = int(total_len) + existing_size if total_len else 0
    with open(DEST_PART, mode) as f:
        while True:
            chunk = resp.read(1024 * 1024)  # 1MB
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_report > 5.0:
                pct = (downloaded / total_size * 100.0) if total_size else 0.0
                mb = downloaded / (1024 * 1024)
                speed = (downloaded - existing_size) / (now - t0) / (1024 * 1024)
                print(f"Progress: {mb:.1f} MB / {total_size / 1024 / 1024:.1f} MB ({pct:.1f}%) @ {speed:.2f} MB/s", flush=True)
                last_report = now

os.rename(DEST_PART, DEST)
print(f"Download complete: {DEST} ({os.path.getsize(DEST) / 1024 / 1024:.2f} MB)")
