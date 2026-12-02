"""Download the ESC-50 dataset (about 600 MB) into data/ESC-50-master.

ESC-50 (K. J. Piczak, 2015) is licensed CC BY-NC 3.0. It is NOT redistributed in
this repository; this script fetches it from the official GitHub repository.
"""
import os
import urllib.request
import zipfile

URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
DEST = os.path.join(os.path.dirname(__file__), "..", "data")


def main() -> None:
    os.makedirs(DEST, exist_ok=True)
    zpath = os.path.join(DEST, "esc50.zip")
    if not os.path.exists(zpath):
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():  # refuse path traversal
            if member.startswith("/") or ".." in member.split("/"):
                raise RuntimeError(f"unsafe path in archive: {member}")
        z.extractall(DEST)
    root = os.path.join(DEST, "ESC-50-master")
    os.makedirs(os.path.join(DEST, "meta"), exist_ok=True)
    with open(os.path.join(root, "meta", "esc50.csv"), "rb") as src, \
            open(os.path.join(DEST, "meta", "esc50.csv"), "wb") as dst:
        dst.write(src.read())
    print("Done. Next: python scripts/extract_embeddings.py --esc50-dir", root)


if __name__ == "__main__":
    main()
