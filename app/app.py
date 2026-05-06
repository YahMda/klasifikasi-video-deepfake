import os
import cv2
import re
import time
import tempfile
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf

# ================================================================
# KONFIGURASI GPU — wajib sebelum import Keras/model apapun
# Membatasi VRAM ke 3 GB agar tidak OOM di RTX 3050 Mobile 4 GB
# ================================================================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=3072)]
        )
    except RuntimeError:
        pass

from mtcnn import MTCNN
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as prep_mobilenet
from tensorflow.keras.applications.efficientnet import preprocess_input as prep_efficientnet
from tensorflow.keras.applications.resnet50 import preprocess_input as prep_resnet
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model

# ================================================================
# PATH KONFIGURASI
# app.py ada di DEEPFAKE_FACE/app/app.py
# BASE_DIR menunjuk ke DEEPFAKE_FACE/
# ================================================================
BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# ================================================================
# KONSTANTA — MARGIN harus identik dengan 1_preprocessing.ipynb
# ================================================================
IMG_SIZE       = (224, 224)
DEFAULT_FRAMES = 10
MARGIN         = 0.3

# ================================================================
# KONFIGURASI KETIGA MODEL CNN
# ================================================================
MODEL_CONFIG = {
    "MobileNetV2": {
        "label":        "MobileNetV2 — Seimbang",
        "builder":      MobileNetV2,
        "preprocessor": prep_mobilenet,
        "weights":      os.path.join(MODELS_DIR, "mobilenetv2_finetuned.h5"),
        "key":          "mobilenetv2",
        "params":       "3,4 Juta Parameter",
        "speed":        "⚡⚡⚡ Cepat",
        "desc":         "Keseimbangan terbaik antara kecepatan dan akurasi. Cocok untuk pemakaian umum.",
    },
    "EfficientNetB0": {
        "label":        "EfficientNetB0 — Efisien",
        "builder":      EfficientNetB0,
        "preprocessor": prep_efficientnet,
        "weights":      os.path.join(MODELS_DIR, "efficientnetb0_finetuned.h5"),
        "key":          "efficientnetb0",
        "params":       "5,3 Juta Parameter",
        "speed":        "⚡⚡⚡ Cepat",
        "desc":         "Compound scaling. Efisien dan konservatif dalam prediksi Fake.",
    },
    "ResNet50": {
        "label":        "ResNet50 — Mendalam",
        "builder":      ResNet50,
        "preprocessor": prep_resnet,
        "weights":      os.path.join(MODELS_DIR, "resnet50_finetuned.h5"),
        "key":          "resnet50",
        "params":       "25,6 Juta Parameter",
        "speed":        "⚡⚡ Sedang",
        "desc":         "Residual learning 50 layer. Paling sensitif mendeteksi artefak Grok AI.",
    },
}

# ================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ================================================================
st.set_page_config(
    page_title="Deteksi Deepfake | ITB STIKOM Bali",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================================================================
# CACHE RESOURCES — MTCNN dan setiap model di-cache mandiri
# ================================================================
@st.cache_resource(show_spinner="Memuat detektor wajah MTCNN...")
def load_detector():
    """
    MTCNN hanya diload SEKALI per sesi.
    Tidak terpengaruh saat user mengganti model di sidebar.
    """
    return MTCNN()


@st.cache_resource(show_spinner="Memuat bobot model CNN...")
def load_model(model_key: str):
    """
    Setiap arsitektur di-cache mandiri berdasarkan model_key.
    Saat user ganti model, hanya model baru yang dibangun ulang.
    Return: (model, is_loaded: bool)
    """
    cfg  = MODEL_CONFIG[model_key]
    base = cfg["builder"](weights=None, include_top=False, input_shape=(224, 224, 3))
    x    = base.output
    x    = GlobalAveragePooling2D()(x)
    x    = Dropout(0.5)(x)
    out  = Dense(1, activation='sigmoid')(x)
    mdl  = Model(inputs=base.input, outputs=out)

    if os.path.exists(cfg["weights"]):
        mdl.load_weights(cfg["weights"])
        return mdl, True
    return mdl, False


# ================================================================
# FUNGSI BANTU: Baca metrik dari file .txt hasil notebook training
# ================================================================
def read_metrics(model_key: str, split: str = "test"):
    """
    Membaca Accuracy, Precision, Recall, F1 dari file report .txt
    yang disimpan otomatis oleh notebook training ke folder results/.
    Return dict atau None jika file belum ada.
    """
    path = os.path.join(RESULTS_DIR, f"{model_key}_report_{split}.txt")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        content = f.read()
    acc = re.search(r'accuracy\s+([\d.]+)', content)
    wt  = re.search(r'weighted avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', content)
    if not acc or not wt:
        return None
    return {
        "accuracy":  float(acc.group(1)),
        "precision": float(wt.group(1)),
        "recall":    float(wt.group(2)),
        "f1":        float(wt.group(3)),
    }


# ================================================================
# FUNGSI UTAMA: Analisis video deepfake end-to-end
# ================================================================
def analyze_video(video_bytes: bytes, model, preprocessor, n_frames: int) -> dict:
    """
    Pipeline lengkap deteksi deepfake:
      1. Tulis video ke file sementara
      2. Ekstrak n_frames secara merata
      3. Deteksi & crop wajah tiap frame (MTCNN)
      4. Batch prediction ke model CNN (lebih efisien dari loop satu-satu)
      5. Ukur inference time
    Return dict hasil atau {"error": pesan_error}.
    """
    detector = load_detector()

    # Tulis ke file sementara agar OpenCV bisa membacanya
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    cap          = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 1
    duration_sec = total_frames / fps

    if total_frames == 0:
        cap.release()
        os.unlink(tmp_path)
        return {"error": "Video tidak dapat dibaca atau durasi 0 detik."}

    frame_indices = [int(i * total_frames / n_frames) for i in range(n_frames)]
    face_batch    = []
    face_previews = []
    bar = st.progress(0, text="Memulai analisis frame...")

    for step, idx in enumerate(frame_indices):
        bar.progress(
            (step + 1) / n_frames,
            text=f"Menganalisis frame {step + 1} / {n_frames}..."
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = detector.detect_faces(frame_rgb)
        if not detections:
            continue

        xb, yb, wb, hb = detections[0]['box']
        x1 = max(0, int(xb - wb * MARGIN))
        y1 = max(0, int(yb - hb * MARGIN))
        x2 = min(frame_rgb.shape[1], int(xb + wb * (1 + MARGIN)))
        y2 = min(frame_rgb.shape[0], int(yb + hb * (1 + MARGIN)))

        crop = frame_rgb[y1:y2, x1:x2]
        if crop.shape[0] == 0 or crop.shape[1] == 0:
            continue

        resized = cv2.resize(crop, IMG_SIZE)
        face_batch.append(preprocessor(resized.astype(np.float32)))
        face_previews.append(resized)

    cap.release()
    os.unlink(tmp_path)

    if not face_batch:
        return {"error": "Tidak ada wajah terdeteksi. Pastikan wajah menghadap kamera dengan pencahayaan cukup."}

    # Batch prediction — satu panggilan GPU untuk semua frame
    batch_arr = np.stack(face_batch, axis=0)        # shape: (N, 224, 224, 3)
    t0        = time.perf_counter()
    preds     = model.predict(batch_arr, verbose=0) # shape: (N, 1)
    infer_ms  = (time.perf_counter() - t0) * 1000

    return {
        "error":         None,
        "avg_pred":      float(np.mean(preds)),
        "per_frame":     preds.flatten().tolist(),
        "face_count":    len(face_batch),
        "face_previews": face_previews,
        "infer_ms":      infer_ms,
        "duration_sec":  duration_sec,
    }


# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.markdown("## 🛡️ Deepfake Detector")
    st.caption(
        "Sistem Klasifikasi Video Deepfake Wajah berbasis "
        "Transfer Learning. Studi kasus: video rekayasa **Grok AI**."
    )
    st.divider()

    # ── Identitas Pengembang ───────────────────────────────────────
    st.markdown("### 👨‍💻 Pengembang")
    st.markdown("**Nama  :** YahMada")
    st.markdown("**NIM   :** *(NIM kamu)*")
    st.markdown("**Prodi :** Sistem Komputer")
    st.markdown("**Kampus:** ITB STIKOM Bali")
    st.divider()

    # ── Pilihan Model ──────────────────────────────────────────────
    st.markdown("### 🧠 Arsitektur CNN")
    model_key = st.selectbox(
        "Pilih model:",
        list(MODEL_CONFIG.keys()),
        format_func=lambda k: MODEL_CONFIG[k]["label"],
        index=0,
    )
    cfg = MODEL_CONFIG[model_key]
    st.caption(f"**{cfg['params']}** · {cfg['speed']}")
    st.caption(cfg["desc"])
    st.divider()

    # ── Ringkasan Performa dari Notebook Training ──────────────────
    st.markdown("### 📈 Performa Model (Test Set)")
    metrics = read_metrics(cfg["key"], split="test")
    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("Akurasi",   f"{metrics['accuracy']  * 100:.1f}%")
        c2.metric("F1-Score",  f"{metrics['f1']        * 100:.1f}%")
        c1.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        c2.metric("Recall",    f"{metrics['recall']    * 100:.1f}%")
        st.caption("Sumber: evaluasi test set notebook training.")
    else:
        st.info("Jalankan notebook training dulu agar metrik muncul di sini.", icon="ℹ️")
    st.divider()

    # ── Konfigurasi Analisis ───────────────────────────────────────
    st.markdown("### ⚙️ Konfigurasi Analisis")
    n_frames  = st.slider("Jumlah frame dianalisis:", 5, 20, DEFAULT_FRAMES, step=1)
    threshold = st.slider(
        "Threshold REAL (≥ nilai ini = REAL):",
        min_value=0.30, max_value=0.70, value=0.50, step=0.05
    )
    st.divider()
    st.caption("GPU VRAM limit: 3.072 MB · RTX 3050 Mobile 4 GB")


# ================================================================
# LOAD MODEL AKTIF
# ================================================================
model, is_loaded = load_model(model_key)

if not is_loaded:
    st.error(
        f"⚠️ Bobot model **{model_key}** tidak ditemukan.\n\n"
        f"Jalankan notebook training **{cfg['key']}** lalu pastikan file "
        f"`{cfg['key']}_finetuned.h5` tersimpan di folder `models/`."
    )

# ================================================================
# HEADER HALAMAN
# ================================================================
st.title("🔍 Sistem Deteksi Video Deepfake Wajah")
st.markdown(
    "Klasifikasi **Real vs Fake** berbasis Transfer Learning  \n"
    "Arsitektur: EfficientNetB0 · MobileNetV2 · ResNet50 · "
    "Studi Kasus: Video Grok AI · ITB STIKOM Bali"
)
st.divider()

# ================================================================
# UPLOAD VIDEO
# ================================================================
col_up, col_info = st.columns([3, 1])

with col_up:
    uploaded = st.file_uploader(
        "📂 Unggah video untuk dianalisis",
        type=["mp4", "mov", "avi"],
        help="Format yang didukung: MP4, MOV, AVI.",
    )

with col_info:
    st.markdown("#### 📌 Petunjuk")
    st.markdown("1. Wajah harus **frontal** (menghadap kamera)")
    st.markdown("2. Pastikan **pencahayaan cukup**")
    st.markdown("3. Ganti model di sidebar untuk perbandingan")
    st.markdown("4. Atur slider frame untuk analisis lebih dalam")

# ================================================================
# PROSES ANALISIS
# ================================================================
if uploaded is not None:
    st.divider()
    col_vid, col_result = st.columns([1, 1])

    with col_vid:
        st.markdown("#### 🎬 Video Input")
        video_bytes = uploaded.read()   # Baca SEKALI — jangan setelah st.video()
        st.video(video_bytes)
        btn = st.button(
            "🚀 Mulai Analisis",
            type="primary",
            disabled=not is_loaded,
            use_container_width=True,
        )

    with col_result:
        st.markdown("#### 📊 Hasil Pemindaian AI")

        if btn:
            with st.spinner(f"Menganalisis dengan {cfg['label']}..."):
                result = analyze_video(video_bytes, model, cfg["preprocessor"], n_frames)

            # ── Error ──────────────────────────────────────────────
            if result.get("error"):
                st.error(result["error"])

            else:
                avg        = result["avg_pred"]
                is_real    = avg >= threshold
                confidence = avg * 100 if is_real else (1 - avg) * 100

                # ── Verdict ────────────────────────────────────────
                if is_real:
                    st.success("✅ KESIMPULAN: WAJAH ASLI (REAL)")
                    color, verdict = "#2ecc71", "REAL"
                else:
                    st.error("❌ KESIMPULAN: MANIPULASI DEEPFAKE (FAKE)")
                    color, verdict = "#e74c3c", "FAKE"

                st.markdown(
                    f"<h2 style='color:{color}; margin:4px 0 14px'>{verdict}</h2>",
                    unsafe_allow_html=True,
                )

                # ── Metrik Singkat ─────────────────────────────────
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Keyakinan",        f"{confidence:.1f}%")
                m2.metric("Frame Dianalisis", result["face_count"])
                m3.metric("Inferensi",        f"{result['infer_ms']:.1f} ms")
                m4.metric("Durasi Video",     f"{result['duration_sec']:.1f} detik")

                st.divider()

                # ── Bar Chart Skor Per Frame ───────────────────────
                st.markdown("**Distribusi Skor Prediksi per Frame**")
                scores     = result["per_frame"]
                bar_colors = ["#2ecc71" if p >= threshold else "#e74c3c" for p in scores]

                fig, ax = plt.subplots(figsize=(6, 2.8))
                fig.patch.set_alpha(0)
                ax.set_facecolor("#1a1a2e")

                ax.bar(range(len(scores)), scores, color=bar_colors, alpha=0.9, width=0.65)
                ax.axhline(threshold, color="white", linestyle="--",
                           linewidth=1.0, alpha=0.6, label=f"Threshold ({threshold:.2f})")
                ax.set_ylim(0, 1)
                ax.set_xlim(-0.5, len(scores) - 0.5)
                ax.set_xlabel("Frame ke-", color="white", fontsize=10)
                ax.set_ylabel("Skor (1=Real, 0=Fake)", color="white", fontsize=10)
                ax.tick_params(colors="white", labelsize=9)
                ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)
                for s in ["top", "right"]:
                    ax.spines[s].set_visible(False)
                for s in ["bottom", "left"]:
                    ax.spines[s].set_color("#444")

                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

                # ── Preview Wajah ──────────────────────────────────
                previews = result["face_previews"]
                if previews:
                    st.divider()
                    st.markdown("**Preview Wajah yang Dianalisis (5 frame pertama)**")
                    cols = st.columns(min(5, len(previews)))
                    for i, (col, face_img) in enumerate(zip(cols, previews[:5])):
                        sc  = scores[i] if i < len(scores) else 0.5
                        lbl = "REAL" if sc >= threshold else "FAKE"
                        col.image(
                            face_img,
                            caption=f"F{i+1} · {lbl} · {sc:.2f}",
                            use_column_width=True,
                        )