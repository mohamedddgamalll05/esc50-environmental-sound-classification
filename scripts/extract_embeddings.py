"""Extract pooled YAMNet embeddings for every ESC-50 clip.

Usage:
    python scripts/extract_embeddings.py --esc50-dir path/to/ESC-50-master --out data/embeddings.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from esc50.features import embed, load_audio, load_yamnet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc50-dir", required=True, help="folder containing meta/esc50.csv and audio/")
    ap.add_argument("--out", default="data/embeddings.npz")
    args = ap.parse_args()

    meta = pd.read_csv(os.path.join(args.esc50_dir, "meta", "esc50.csv"))
    yamnet = load_yamnet()
    feats = np.zeros((len(meta), 2048), dtype=np.float32)
    t0 = time.time()
    for i, fn in enumerate(meta["filename"]):
        feats[i] = embed(yamnet, load_audio(os.path.join(args.esc50_dir, "audio", fn)))
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(meta)} clips, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=feats, filename=meta["filename"].values,
                        fold=meta["fold"].values, target=meta["target"].values,
                        category=meta["category"].values)
    print(f"saved {feats.shape} to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
