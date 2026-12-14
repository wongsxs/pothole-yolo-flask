import os
import cv2
from flask import Flask, Response, send_from_directory
from ultralytics import YOLO

app = Flask(__name__)

# Gunakan 0 untuk webcam/dashcam, atau isi path file video (misal 'sample_road.mp4')
VIDEO_SOURCE = os.environ.get("VIDEO_SOURCE", "0")
MODEL_PATH = os.environ.get("MODEL_PATH", "../model/pothole.pt")
CONF_THRESH = float(os.environ.get("CONF_THRESH", "0.40"))

yolo_model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def video_stream_generator():
    source = int(VIDEO_SOURCE) if VIDEO_SOURCE.isdigit() else VIDEO_SOURCE
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Tidak dapat membuka sumber video ({VIDEO_SOURCE}).")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if not VIDEO_SOURCE.isdigit():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop jika input berupa file video
                    continue
                break

            if yolo_model is not None:
                results = yolo_model(frame, imgsz=640, conf=CONF_THRESH, verbose=False)
                annotated = results[0].plot()
                count = len(results[0].boxes)
                color = (0, 255, 136) if count == 0 else (0, 210, 255) if count <= 2 else (60, 60, 255)
                cv2.putText(
                    annotated,
                    f"LUBANG TERDETEKSI: {count}",
                    (18, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    color,
                    3,
                    cv2.LINE_AA,
                )
            else:
                annotated = frame

            ret, buffer = cv2.imencode(".jpg", annotated)
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/video_stream")
def video_stream():
    return Response(
        video_stream_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)
