# Klasifikasi Video Deepfake Wajah
**Menggunakan CNN dengan Pendekatan Transfer Learning**  
Studi Kasus: Video Rekayasa Grok AI  
ITB STIKOM Bali — YahMada

---

## Struktur Folder

```
DEEPFAKE_FACE/
├── app/
│   └── app.py                        ← Aplikasi web Streamlit
├── dataset/
│   ├── fake/                         ← 70 video deepfake Grok AI (.mp4)
│   └── real/                         ← 70 video webcam asli (.mp4)
├── models/
│   ├── mobilenetv2_awal.h5
│   ├── mobilenetv2_finetuned.h5
│   ├── efficientnetb0_awal.h5
│   ├── efficientnetb0_finetuned.h5
│   ├── resnet50_awal.h5
│   └── resnet50_finetuned.h5
├── notebooks/
│   ├── 1_preprocessing.ipynb         ← Ekstraksi wajah MTCNN + split 70:15:15
│   ├── 2_training_mobilenet.ipynb    ← Training + evaluasi MobileNetV2
│   ├── 3_training_efficientnet.ipynb ← Training + evaluasi EfficientNetB0
│   ├── 4_training_resnet50.ipynb     ← Training + evaluasi ResNet50
│   └── gpu_testing.ipynb
├── processed_data/
│   ├── train/  fake/  real/
│   ├── val/    fake/  real/
│   └── test/   fake/  real/          ← wajib ada untuk evaluasi final
├── results/                           ← dibuat otomatis oleh notebook
│   ├── mobilenetv2_cm_val.png
│   ├── mobilenetv2_cm_test.png
│   ├── mobilenetv2_report_val.txt
│   ├── mobilenetv2_report_test.txt
│   ├── efficientnetb0_cm_*.png/txt
│   ├── resnet50_cm_*.png/txt
│   ├── *_training_history.png
│   ├── preprocessing_sample.png
│   └── perbandingan_model.csv        ← tabel untuk BAB IV laporan TA
├── requirements.txt
└── README.md
```

## Urutan Pengerjaan

1. Taruh video di `dataset/fake/` dan `dataset/real/`
2. Jalankan `1_preprocessing.ipynb` → hasilkan `processed_data/` (train/val/test)
3. Jalankan `2_training_mobilenet.ipynb`
4. Jalankan `3_training_efficientnet.ipynb`
5. Jalankan `4_training_resnet50.ipynb`
6. Confusion matrix + report tersimpan otomatis di `results/`
7. Jalankan Cell 13 di notebook ResNet50 → buat `perbandingan_model.csv`
8. Jalankan aplikasi web: `streamlit run app/app.py`

## Cara Install

```bash
# 1. Buat environment Anaconda
conda create -n deepfake_env python=3.10
conda activate deepfake_env

# 2. Install CUDA & cuDNN (untuk RTX 3050)
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1

# 3. Install dependensi Python
pip install -r requirements.txt
```

## Cara Menjalankan Aplikasi

```bash
conda activate deepfake_env
cd DEEPFAKE_FACE
streamlit run app/app.py
```

## Pengembang
- **Nama   :** Komang Mada Maha Putra Wilwatikta
- **NIM    :** 220010012
- **Prodi  :** Sistem Komputer
- **Kampus :** ITB STIKOM Bali