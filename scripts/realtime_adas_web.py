"""Serve a local camera or recording with pedestrian detections."""

import argparse
import logging
import math
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, Response, jsonify, render_template

from realtime_adas_demo import (
    DEFAULT_MODEL,
    INPUT_SIZE,
    assess_adas_risk,
    run_inference,
)


LOGGER = logging.getLogger(__name__)


def draw_detections(frame, detections):
    height, width = frame.shape[:2]
    highest_risk = 0
    for detection in detections:
        risk, color, severity = assess_adas_risk(detection["box"], width, height)
        highest_risk = max(highest_risk, severity)
        x1, y1, x2, y2 = detection["box"].astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"Pedestrian {detection['score']:.2f} | {risk}"
        cv2.putText(
            frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 0, 0), 4, cv2.LINE_AA,
        )
        cv2.putText(
            frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 1, cv2.LINE_AA,
        )
    return highest_risk


class VideoFeed:
    def __init__(self, source, session, confidence):
        self.source = source
        self.live = isinstance(source, int)
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.outputs = session.get_outputs()
        self.confidence = confidence
        self.changed = Condition()
        self.stopped = Event()
        self.replay_requested = Event()
        self.sequence = 0
        self.jpeg = None
        self.status = self._status("connecting")
        self.worker = Thread(target=self._run, name="video-feed", daemon=True)

    def _status(self, state, count=0, risk=0, latency=None, fps=None):
        return {
            "mode": "live" if self.live else "replay",
            "state": state,
            "count": count,
            "risk": risk,
            "latency_ms": round(latency, 1) if latency is not None else None,
            "inference_fps": round(fps, 1) if fps is not None else None,
        }

    def start(self):
        self.worker.start()

    def stop(self):
        self.stopped.set()
        self.replay_requested.set()
        with self.changed:
            self.changed.notify_all()
        self.worker.join(timeout=3)

    def get_status(self):
        with self.changed:
            return self.status.copy()

    def request_replay(self):
        with self.changed:
            if self.live or self.status["state"] not in ("ended", "error"):
                return False
            self._publish("connecting")
            self.replay_requested.set()
            return True

    def multipart(self):
        last_sequence = -1
        while not self.stopped.is_set():
            with self.changed:
                self.changed.wait_for(
                    lambda: self.stopped.is_set() or self.sequence != last_sequence
                )
                if self.stopped.is_set():
                    return
                last_sequence = self.sequence
                jpeg = self.jpeg
            if jpeg is None:
                return
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    def _publish(self, state, jpeg=None, count=0, risk=0, latency=None, fps=None):
        with self.changed:
            self.jpeg = jpeg
            self.status = self._status(state, count, risk, latency, fps)
            self.sequence += 1
            self.changed.notify_all()

    def _run(self):
        while not self.stopped.is_set():
            try:
                state = self._capture()
            except Exception:
                LOGGER.exception("Gagal memproses sumber video")
                state = "error"
            if self.stopped.is_set():
                return
            self._publish(state)
            if self.live and state == "signal_lost":
                self.stopped.wait(2)
            elif self.live:
                return
            else:
                self.replay_requested.wait()
                self.replay_requested.clear()

    def _capture(self):
        capture = cv2.VideoCapture(self.source)
        try:
            if not capture.isOpened():
                return "signal_lost" if self.live else "error"
            source_fps = capture.get(cv2.CAP_PROP_FPS) if not self.live else 0
            interval = 1 / source_fps if math.isfinite(source_fps) and source_fps > 0 else 1 / 25
            has_frames = False
            while not self.stopped.is_set():
                started = monotonic()
                ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    if self.live:
                        return "signal_lost"
                    return "ended" if has_frames else "error"
                has_frames = True
                detections, latency, fps = run_inference(
                    self.session, self.input_name, self.outputs, frame, self.confidence,
                )
                risk = draw_detections(frame, detections)
                encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not encoded:
                    raise RuntimeError("Frame gagal dikonversi ke JPEG")
                self._publish("active", jpeg.tobytes(), len(detections), risk, latency, fps)
                if not self.live:
                    self.stopped.wait(max(0, interval - (monotonic() - started)))
        finally:
            capture.release()


def create_app(feed):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("adas_dashboard.html")

    @app.get("/status")
    def status():
        return jsonify(feed.get_status()), {"Cache-Control": "no-store"}

    @app.get("/video_feed")
    def video_feed():
        return Response(
            feed.multipart(), mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/replay")
    def replay():
        if not feed.request_replay():
            return jsonify(error="Replay belum bisa dimulai ulang."), 409
        return jsonify(feed.get_status()), 202

    return app


def main():
    parser = argparse.ArgumentParser(description="Dashboard ADAS lokal dengan Flask")
    parser.add_argument("--source", default="0", help="Indeks kamera atau path rekaman MP4")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path model ONNX FP32")
    parser.add_argument("--conf", type=float, default=0.45, help="Ambang confidence, 0 sampai 1")
    parser.add_argument("--port", type=int, default=5000, help="Port dashboard lokal")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf harus berada di antara 0 dan 1")
    if not 1 <= args.port <= 65535:
        parser.error("--port harus berada di antara 1 dan 65535")
    if not args.model.is_file():
        parser.error(f"Model ONNX tidak ditemukan: {args.model}. Tentukan lokasinya dengan --model.")

    source = int(args.source) if args.source.isdecimal() else Path(args.source)
    if isinstance(source, Path):
        if not source.is_file() or source.suffix.lower() != ".mp4":
            parser.error(f"--source harus berupa indeks kamera atau file MP4 yang tersedia: {source}")
        source = str(source.resolve())

    try:
        session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        feed = VideoFeed(source, session, args.conf)
        sample = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        run_inference(session, feed.input_name, feed.outputs, sample, args.conf)
    except Exception as exc:
        parser.exit(2, f"Model ONNX gagal dijalankan ({args.model}): {exc}\n")

    print(f"Dashboard ADAS: http://127.0.0.1:{args.port}", flush=True)
    feed.start()
    try:
        create_app(feed).run(host="127.0.0.1", port=args.port, use_reloader=False, threaded=True)
    finally:
        feed.stop()


if __name__ == "__main__":
    main()
