import os
import tempfile

import joblib
import librosa
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
import streamlit as st
from parselmouth.praat import call
from scipy.signal import butter, sosfiltfilt

SR, N_FFT, HOP, TOP_DB = 8000, 256, 64, 30


def butterworth_filter(x):
    sos = butter(4, [70, 3500], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x)


def praat_features(path):
    snd = parselmouth.Sound(path)
    pitch = call(snd, "To Pitch", 0.0, 75, 500)
    f = {"f0_mean": call(pitch, "Get mean", 0, 0, "Hertz"),
         "f0_sd": call(pitch, "Get standard deviation", 0, 0, "Hertz")}
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    for name in ["local", "rap", "ppq5"]:
        f[f"jitter_{name}"] = call(pp, f"Get jitter ({name})",
                                   0, 0, 0.0001, 0.02, 1.3)
    for name in ["local", "apq3", "apq5"]:
        f[f"shimmer_{name}"] = call([snd, pp], f"Get shimmer ({name})",
                                    0, 0, 0.0001, 0.02, 1.3, 1.6)
    harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    f["hnr"] = call(harm, "Get mean", 0, 0)
    return f


def mfcc_features(path):
    x, _ = sf.read(path, dtype="float32")
    m = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=13, n_fft=256,
                             hop_length=64, n_mels=40)
    d = librosa.feature.delta(m)
    f = {}
    for name, mat in [("mfcc", m), ("dmfcc", d)]:
        for i in range(13):
            f[f"{name}{i+1}_mean"] = mat[i].mean()
            f[f"{name}{i+1}_sd"] = mat[i].std()
    return f


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


st.title("🎙️ Parkinson's Detection from Voice")
st.write("Lambi **'aaah'** awaaz ki WAV file upload karein (2 se 5 second).")
st.warning("Ye sirf university project demo hai, medical diagnosis nahi. "
           "Model chhote dataset (81 recordings) par train hua hai.")

file = st.file_uploader("WAV file", type=["wav"])

if file:
    st.audio(file)
    if st.button("Predict"):
        try:
            x, sr = sf.read(file)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
            if len(x) < 1.5 * SR or np.abs(x).max() == 0:
                st.error("Recording mein kam az kam 1.5 second ki saaf awaaz honi chahiye.")
                st.stop()
            x = x / np.abs(x).max()      # training audio peak-normalised thi

            _, (start, end) = librosa.effects.trim(
                x, top_db=TOP_DB, frame_length=N_FFT, hop_length=HOP)
            y = butterworth_filter(x)[start:end]

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "a.wav")
                sf.write(path, y, SR, subtype="FLOAT")
                feats = {**praat_features(path), **mfcc_features(path)}

            bundle = load_model()
            row = pd.DataFrame([feats])[bundle["columns"]]
            if row.isna().any().any():
                st.error("Awaaz saaf detect nahi hui. Saaf 'aaah' recording try karein.")
                st.stop()

            pred = bundle["model"].predict(row.values)[0]
            score = bundle["model"].predict_proba(row.values)[0, 1]

            if pred == 1:
                st.error("Result: Parkinson's (PD) jaisa voice pattern")
            else:
                st.success("Result: Healthy (HC) jaisa voice pattern")
            st.metric("Model ka PD score", f"{score:.0%}")

            st.subheader("Voice features")
            st.table(pd.DataFrame({
                "Feature": ["Pitch (Hz)", "Jitter", "Shimmer", "HNR (dB)"],
                "Value": [f"{feats['f0_mean']:.1f}", f"{feats['jitter_local']:.4f}",
                          f"{feats['shimmer_local']:.4f}", f"{feats['hnr']:.2f}"]}))
        except Exception as e:
            st.error(f"File process nahi ho saki: {e}")
