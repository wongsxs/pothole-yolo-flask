import os
import cv2
import base64
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from ultralytics import YOLO

app = Flask(__name__)

# Simpan model hasil training Colab ke folder model/pothole.pt
MODEL_PATH = os.environ.get("MODEL_PATH", "model/pothole.pt")

try:
    if os.path.exists(MODEL_PATH):
        yolo_model = YOLO(MODEL_PATH)
        print(f"Model YOLO berhasil dimuat dari: {MODEL_PATH}")
    else:
        print(f"PERINGATAN: {MODEL_PATH} belum ditemukan. Jalankan train_pothole_yolo11n.ipynb dulu!")
        yolo_model = None
except Exception as e:
    print(f"Error loading model: {e}")
    yolo_model = None


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if yolo_model is None:
        return jsonify({
            "error": f"Model '{MODEL_PATH}' belum ditemukan. Unduh pothole.pt dari Colab dan simpan ke folder model/."
        }), 500

    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file gambar yang di-upload."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nama file tidak valid."}), 400

    conf_thresh = float(request.form.get("conf", 0.35))

    try:
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Gagal membaca file gambar."}), 400

        results = yolo_model(img, conf=conf_thresh, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                coords = [round(x, 2) for x in box.xyxy[0].tolist()]
                conf = round(float(box.conf[0]), 4)
                cls_id = int(box.cls[0])
                class_name = yolo_model.names[cls_id]
                detections.append({
                    "box": coords,
                    "class": class_name,
                    "confidence": conf,
                })

        count = len(detections)
        if count == 0:
            road_status = "AMAN"
        elif count <= 2:
            road_status = "WASPADA"
        else:
            road_status = "BAHAYA"

        annotated_img = results[0].plot()
        _, buffer = cv2.imencode(".jpg", annotated_img)
        img_base64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "pothole_count": count,
            "road_status": road_status,
            "conf_threshold": conf_thresh,
            "detections": detections,
            "image": f"data:image/jpeg;base64,{img_base64}",
        })

    except Exception as e:
        print(f"Inference Error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
