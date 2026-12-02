"""Streamlit demo: upload a short sound clip and get the top-5 ESC-50 classes.

Run:  streamlit run app.py
Needs models/yamnet_logreg.npz (created by scripts/evaluate_folds.py) and internet
access on first run to download YAMNet from TensorFlow Hub.
"""
import os
import sys
import tempfile

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from esc50.classifier import LinearSoundClassifier  # noqa: E402
from esc50.features import embed, load_audio, load_yamnet  # noqa: E402

MODEL = os.path.join(os.path.dirname(__file__), "models", "yamnet_logreg.npz")

st.set_page_config(page_title="ESC-50 sound classifier", layout="centered")
st.title("Environmental sound classifier (ESC-50)")
st.caption("Frozen YAMNet embeddings + logistic regression. 5-fold CV accuracy is reported in the README. "
           "The model only knows the 50 ESC-50 classes.")


@st.cache_resource
def resources():
    return load_yamnet(), LinearSoundClassifier.load(MODEL)


if not os.path.exists(MODEL):
    st.error("Model file missing: run `python scripts/evaluate_folds.py` first.")
    st.stop()

up = st.file_uploader("Audio clip (wav / ogg / flac, about 5 s)", type=["wav", "ogg", "flac"])
if up is not None:
    st.audio(up)
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1]) as f:
        f.write(up.getvalue())
        path = f.name
    try:
        yamnet, clf = resources()
        top = clf.top_k(embed(yamnet, load_audio(path)), k=5)
        st.subheader(f"Prediction: {top[0][0].replace('_', ' ')}")
        st.bar_chart({label.replace("_", " "): p for label, p in top})
    except Exception as exc:  # show a readable error instead of a stack trace
        st.error(f"Could not process this file: {exc}")
    finally:
        os.unlink(path)
