# 🕳️ Pothole AI Detector — YOLO11n + Flask + OpenCV

Aplikasi **Custom Object Detection** berbasis **Ultralytics YOLO11n**, **OpenCV**, dan **Flask** untuk mendeteksi **jalan berlubang (*pothole*)** secara otomatis melalui upload gambar maupun kamera/dashcam *real-time*.

## Fitur Utama
- **Training Notebook Siap Pakai (`train_pothole_yolo11n.ipynb`):** Otomatis mengunduh dataset publik Pothole Detection (format YOLO) dari Kaggle (`anggadwisunarto/potholes-detection-yolov8`) dan melatih model `yolo11n.pt` di Google Colab GPU.
- **Mode 1 — Upload Gambar (`app.py` + `index.html`):** Deteksi lubang jalan pada foto, lengkap dengan slider *confidence threshold*, jumlah lubang, dan indikator status jalan (`AMAN` / `WASPADA` / `BAHAYA`).
- **Mode 2 — Real-Time Kamera / Video (`realtime/app.py`):** Streaming MJPEG ke browser menggunakan `cv2.VideoCapture` (mendukung webcam langsung maupun file video dashcam `.mp4`).

---

## Struktur Folder
```text
pothole-yolo-flask/
├── train_pothole_yolo11n.ipynb   # Notebook training YOLO11n di Google Colab
├── app.py                        # Server Flask mode upload gambar (/predict)
├── index.html                    # UI web upload gambar
├── requirements.txt              # Dependensi Python
├── model/
│   └── README.md                 # Simpan hasil training pothole.pt di sini
└── realtime/
    ├── app.py                    # Server Flask mode webcam/dashcam real-time
    └── index.html                # UI web stream MJPEG
```

---

## Cara Training Model (`pothole.pt`) di Google Colab
1. Buka `train_pothole_yolo11n.ipynb` di **Google Colab**.
2. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU**.
3. Jalankan semua sel (**Runtime → Run all**).
4. Setelah selesai (±5–8 menit), file `pothole.pt` akan otomatis terunduh. Salin ke folder `model/pothole.pt`.

---

## Cara Menjalankan Secara Lokal

### 1. Clone & Buat Virtual Environment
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
Buka browser di `http://127.0.0.1:5000`.

### 3. Jalankan Mode Real-Time Webcam / Video Dashcam
```powershell
cd realtime
python app.py
```
*(Opsional: untuk menguji pakai file video dashcam, set `$env:VIDEO_SOURCE = "jalan.mp4"` sebelum `python app.py`).*
