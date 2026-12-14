# 🕳️ Pothole AI Detector — YOLO11n + Flask + OpenCV

Aplikasi **Custom Object Detection** berbasis **Ultralytics YOLO11n**, **OpenCV**, dan **Flask** untuk mendeteksi **jalan berlubang (*pothole*)** secara otomatis melalui upload gambar maupun kamera/dashcam *real-time*.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wongsxs/pothole-yolo-flask/blob/main/train_pothole_yolo11n.ipynb)

---

## 📊 Hasil Training Model (`model/pothole.pt`)

Model dilatih menggunakan **Google Colab T4 GPU** dengan dataset publik [Potholes Detection YOLO (Kaggle)](https://www.kaggle.com/datasets/anggadwisunarto/potholes-detection-yolov8) (**1.580 gambar train** + **395 gambar validasi** / 1.394 objek lubang):

| Metrik Evaluasi | Epoch 1 | Epoch 25 (Final) |
| :--- | :---: | :---: |
| **Precision** | 47.6% | **80.3%** |
| **Recall** | 43.4% | **68.9%** |
| **mAP@50** | 41.3% | **78.2%** |
| **mAP@50-95** | 21.3% | **52.1%** |
| **Val Cls Loss** | 3.36 | **0.89** |
| **Ukuran Model (`pothole.pt`)** | — | **5.23 MB** |

### 🖼️ Contoh Hasil Deteksi Validasi (`val_batch0_pred.jpg`)
![Contoh Deteksi Jalan Berlubang](docs/val_batch0_pred.jpg)

### 📈 Grafik Training & Evaluasi (`results.png`)
![Grafik Training YOLO11n Pothole](docs/results.png)

### 🎯 Confusion Matrix (`confusion_matrix_normalized.png`)
![Confusion Matrix](docs/confusion_matrix_normalized.png)

---

## Fitur Utama
- **Model Siap Pakai (`model/pothole.pt` — 5.23 MB):** Langsung bisa dijalankan di CPU laptop tanpa perlu training ulang.
- **Mode 1 — Upload Gambar (`app.py` + `index.html`):** Deteksi lubang jalan pada foto, lengkap dengan slider *confidence threshold*, jumlah lubang terdeteksi, dan indikator status jalan (`AMAN` / `WASPADA` / `BAHAYA`).
- **Mode 2 — Real-Time Kamera / Video (`realtime/app.py`):** Streaming MJPEG ke browser menggunakan `cv2.VideoCapture` (mendukung webcam langsung maupun file video dashcam `.mp4`).

---

## Struktur Folder
```text
pothole-yolo-flask/
├── model/
│   └── pothole.pt                        # Model YOLO11n siap pakai (5.23 MB)
├── docs/
│   ├── val_batch0_pred.jpg               # Contoh prediksi validasi (bounding box)
│   ├── results.png                       # Grafik training & validasi
│   ├── confusion_matrix_normalized.png   # Confusion matrix
│   └── results.csv                       # Metrik lengkap per epoch
├── train_pothole_yolo11n.ipynb           # Notebook training Google Colab GPU
├── app.py                                # Server Flask mode upload gambar (/predict)
├── index.html                            # UI web upload gambar
├── requirements.txt                      # Dependensi Python
└── realtime/
    ├── app.py                            # Server Flask mode webcam/dashcam real-time
    └── index.html                        # UI web stream MJPEG
```

---

## Cara Menjalankan di Laptop (VS Code)

### 1. Clone & Install Library
```powershell
git clone https://github.com/wongsxs/pothole-yolo-flask.git
cd pothole-yolo-flask
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Jalankan Mode Upload Gambar
```powershell
python app.py
```
Buka browser di `http://127.0.0.1:5000`, unggah foto jalan berlubang, dan klik **Deteksi Lubang**.

### 3. Jalankan Mode Real-Time Webcam / Video Dashcam
```powershell
cd realtime
python app.py
```
*(Untuk menguji dengan file video dashcam `.mp4`, jalankan `$env:VIDEO_SOURCE = "jalan.mp4"; python app.py`).*
