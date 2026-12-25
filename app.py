import streamlit as st
import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from inference import predict_audio_deepfake

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Deepfake Detector", layout="wide", page_icon="🎧")

# ---------------- CSS ----------------
st.markdown("""
<style>
.main {background-color: #0E1117;}
.block-container {padding-top: 2rem;}
h1 {font-size: 42px;}
.upload-box {
    border: 2px dashed #444;
    padding: 40px;
    text-align: center;
    border-radius: 15px;
    background-color: #161A23;
}
.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
}
.fake {background: linear-gradient(135deg, #ff4b4b, #ff0000);}
.real {background: linear-gradient(135deg, #00c897, #00ffa3);}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("# 🎧 Deepfake Audio Detection")
st.caption("Vision Transformer • Mel Spectrogram • Real vs Synthetic")

st.divider()

# ---------------- UPLOAD ----------------
st.markdown('<div class="upload-box">⬆️ Drag & Drop Audio (WAV/FLAC)</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["wav", "flac"])

if uploaded_file:
    temp_path = "temp.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    col1, col2 = st.columns([1,1])

    # -------- LEFT PANEL --------
    with col1:
        st.subheader("🔊 Audio")

        st.audio(uploaded_file)

        # Waveform
        y, sr = librosa.load(temp_path, sr=16000)
        fig, ax = plt.subplots(figsize=(6,2))
        librosa.display.waveshow(y, sr=sr, ax=ax)
        ax.set_title("Waveform")
        st.pyplot(fig)

    # -------- RIGHT PANEL --------
    with col2:
        st.subheader("🧠 Model Analysis")

        progress = st.progress(0)

        # Fake "animation"
        for i in range(0, 100, 10):
            progress.progress(i)

        with st.spinner("Extracting features + running ViT..."):
            prediction, confidence = predict_audio_deepfake(temp_path)

        progress.progress(100)

        # Spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)

        fig2, ax2 = plt.subplots(figsize=(6,3))
        librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax2)
        ax2.set_title("Mel Spectrogram")
        st.pyplot(fig2)

        st.divider()

        # Result UI
        if prediction == "FAKE":
            st.markdown('<div class="result-card fake">🚨 FAKE AUDIO</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-card real">✅ REAL AUDIO</div>', unsafe_allow_html=True)

        st.markdown("### Confidence Score")
        st.progress(confidence/100)
        st.write(f"**{confidence:.2f}% certainty**")

    os.remove(temp_path)

else:
    st.info("Upload an audio file to begin.")