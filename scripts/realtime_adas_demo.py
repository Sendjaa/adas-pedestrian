import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent

DEFAULT_MODEL = PROJECT_ROOT / "models" / "optimized" / "mobilenet_ssd_fp32.onnx"
TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "processed" / "images" / "test"
RESULTS_DIR = PROJECT_ROOT / "results"

INPUT_SIZE = 300
WINDOW_NAME = "ADAS Pedestrian Detection (ONNX Runtime)"


def parse_onnx_outputs(outputs: list, output_metas: list):
    """Memetakan boxes, labels, dan scores secara otomatis berdasarkan tipe tensor."""
    boxes, labels, scores = None, None, None
    for out_val, meta in zip(outputs, output_metas):
        arr = np.asarray(out_val)
        if arr.ndim == 2 and arr.shape[-1] == 4:
            boxes = arr.astype(np.float32)
        elif "int" in meta.type:
            labels = arr.astype(np.int64).reshape(-1)
        else:
            scores = arr.astype(np.float32).reshape(-1)
    return boxes, labels, scores


def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Konversi frame BGR OpenCV menjadi tensor NCHW [1, 3, 300, 300] float32."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(frame_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.expand_dims(tensor, axis=0)


def is_valid_pedestrian(box: np.ndarray, frame_w: int, frame_h: int) -> bool:
    """Menyaring false positive berdasarkan proporsi tubuh manusia & posisi jalan."""
    x1, y1, x2, y2 = box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    aspect_ratio = box_h / box_w
    height_ratio = box_h / float(frame_h)
    bottom_ratio = y2 / float(frame_h)

    if not (1.25 <= aspect_ratio <= 3.8):
        return False
    if not (0.07 <= height_ratio <= 0.85):
        return False
    if bottom_ratio < 0.40:
        return False
    return True


def assess_adas_risk(box: np.ndarray, frame_w: int, frame_h: int):
    """Menentukan status risiko tabrakan berdasarkan rasio tinggi bounding box dan posisi horizontal."""
    x1, y1, x2, y2 = box
    box_h = max(1.0, y2 - y1)
    center_x = (x1 + x2) / 2.0

    height_ratio = box_h / float(frame_h)
    in_driving_corridor = (0.25 * frame_w) <= center_x <= (0.75 * frame_w)

    if height_ratio >= 0.35 and in_driving_corridor:
        return "DANGER", (0, 0, 255), 3
    elif height_ratio >= 0.20 or (height_ratio >= 0.15 and in_driving_corridor):
        return "CAUTION", (0, 200, 255), 2
    else:
        return "SAFE", (0, 220, 0), 1


def draw_adas_hud(
    frame: np.ndarray,
    detections: list,
    latency_ms: float,
    fps: float,
    paused: bool = False,
    frame_idx: int = 0,
    total_frames: int = 0,
):
    """Menggambar bounding box, zona jalur ADAS, status player, dan panel informasi real-time."""
    h, w = frame.shape[:2]
    highest_risk = 0

    overlay = frame.copy()
    corridor_pts = np.array([
        [int(0.18 * w), h],
        [int(0.38 * w), int(0.55 * h)],
        [int(0.62 * w), int(0.55 * h)],
        [int(0.82 * w), h],
    ], dtype=np.int32)
    cv2.polylines(overlay, [corridor_pts], isClosed=True, color=(255, 200, 0), thickness=2)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    for det in detections:
        x1, y1, x2, y2 = det["box"].astype(int)
        score = det["score"]
        status, color, risk_level = assess_adas_risk(det["box"], w, h)
        highest_risk = max(highest_risk, risk_level)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_text = f"Pedestrian {score:.2f} [{status}]"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            frame,
            label_text,
            (x1 + 3, max(15, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 0, 0) if status != "DANGER" else (255, 255, 255),
            2,
        )

    # Header HUD Metrik Performa
    cv2.rectangle(frame, (10, 10), (310, 95), (20, 20, 20), -1)
    cv2.putText(frame, f"FPS     : {fps:.1f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(frame, f"Latency : {latency_ms:.1f} ms", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Detected: {len(detections)} pedestrian(s)", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 2)

    # Banner Peringatan Utama ADAS
    if highest_risk == 3:
        banner_text, banner_color = "WARNING: PEDESTRIAN TOO CLOSE - BRAKE!", (0, 0, 255)
    elif highest_risk == 2:
        banner_text, banner_color = "CAUTION: PEDESTRIAN AHEAD", (0, 180, 255)
    else:
        banner_text, banner_color = "ADAS STATUS: CLEAR", (0, 180, 0)

    (bw, _), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    bx = max(325, (w - bw) // 2)
    cv2.rectangle(frame, (bx - 10, 10), (bx + bw + 10, 48), banner_color, -1)
    cv2.putText(frame, banner_text, (bx, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Footer Bar Kontrol Player
    bar_h = 34
    cv2.rectangle(frame, (0, h - bar_h), (w, h), (20, 20, 20), -1)
    state_label = "PAUSED" if paused else "PLAYING"
    state_color = (0, 200, 255) if paused else (0, 255, 0)
    frame_info = f"{frame_idx + 1}/{total_frames}" if total_frames > 0 else "LIVE"
    ctrl_text = f"[{state_label}] Frame: {frame_info}  |  SPACE:Play/Pause  A/D:Prev/Next  J/L:-/+30  R:Restart  Q:Quit"
    cv2.putText(frame, ctrl_text, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_color, 1, cv2.LINE_AA)

    return frame


class FramePlayer:
    """Membungkus sumber gambar test, video .mp4, atau webcam agar mendukung seek/prev/next."""

    def __init__(self, source: str):
        self.source = source
        self.mode = None
        self.img_paths = []
        self.cap = None
        self.total_frames = 0
        self.current_idx = 0

        if source.lower() == "test":
            self.mode = "images"
            self.img_paths = sorted(TEST_IMAGES_DIR.glob("*.jpg")) + sorted(TEST_IMAGES_DIR.glob("*.png"))
            if not self.img_paths:
                raise FileNotFoundError(f"Tidak ada gambar ditemukan di {TEST_IMAGES_DIR}")
            self.total_frames = len(self.img_paths)
            print(f"[INFO] Mode simulasi dashcam menggunakan {self.total_frames} gambar TEST.")
        else:
            cap_source = int(source) if source.isdigit() else source
            self.cap = cv2.VideoCapture(cap_source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Gagal membuka sumber video/kamera: {source}")
            if source.isdigit():
                self.mode = "webcam"
                self.total_frames = 0
            else:
                self.mode = "video"
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"[INFO] Membuka stream video dari sumber: {source} ({self.total_frames} frame)")

    @property
    def can_seek(self) -> bool:
        return self.mode in ("images", "video") and self.total_frames > 0

    def read_at(self, idx: int):
        if self.mode == "images":
            idx = max(0, min(self.total_frames - 1, idx))
            self.current_idx = idx
            frame = cv2.imread(str(self.img_paths[idx]))
            return frame is not None, frame

        if self.mode == "video":
            idx = max(0, min(self.total_frames - 1, idx))
            if idx != self.current_idx or not self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self.cap.read()
            if ret:
                self.current_idx = idx
            return ret, frame

        # Mode webcam (live)
        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()


def run_inference(session, input_name, output_metas, frame, conf_thresh: float):
    orig_h, orig_w = frame.shape[:2]
    input_tensor = preprocess_frame(frame)

    t_start = time.perf_counter()
    outputs = session.run(None, {input_name: input_tensor})
    t_end = time.perf_counter()

    latency_ms = (t_end - t_start) * 1000.0
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

    boxes, labels, scores = parse_onnx_outputs(outputs, output_metas)
    scale_x = orig_w / INPUT_SIZE
    scale_y = orig_h / INPUT_SIZE

    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if label == 1 and score >= conf_thresh:
            scaled_box = np.array([
                np.clip(box[0] * scale_x, 0, orig_w),
                np.clip(box[1] * scale_y, 0, orig_h),
                np.clip(box[2] * scale_x, 0, orig_w),
                np.clip(box[3] * scale_y, 0, orig_h),
            ], dtype=np.float32)

            if is_valid_pedestrian(scaled_box, orig_w, orig_h):
                detections.append({"box": scaled_box, "score": float(score)})

    return detections, latency_ms, fps


def main():
    parser = argparse.ArgumentParser(description="Real-Time ADAS Pedestrian Detection Demo")
    parser.add_argument("--source", type=str, default="test", help="'test' (gambar KITTI), '0' (webcam), atau path file video .mp4")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path ke file model .onnx")
    parser.add_argument("--conf", type=float, default=0.45, help="Ambang confidence score deteksi (default: 0.45)")
    parser.add_argument("--save", action="store_true", help="Simpan hasil deteksi ke results/adas_demo_output.mp4")
    args = parser.parse_args()

    available_providers = ort.get_available_providers()
    providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available_providers]

    session = ort.InferenceSession(args.model, providers=providers)
    input_name = session.get_inputs()[0].name
    output_metas = session.get_outputs()
    print(f"[INFO] Model dimuat: {Path(args.model).name} | Provider: {providers[0]}")
    print("[INFO] Kontrol: SPACE=Pause/Play | A/D=Prev/Next | J/L=-/+30 | R=Restart | Q/ESC=Keluar")

    player = FramePlayer(args.source)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Trackbar untuk seek frame (hanya untuk video/images)
    trackbar_updating = {"flag": False}
    seek_request = {"idx": None}

    def on_trackbar(val):
        if not trackbar_updating["flag"]:
            seek_request["idx"] = val

    if player.can_seek:
        cv2.createTrackbar("Progress", WINDOW_NAME, 0, max(1, player.total_frames - 1), on_trackbar)

    writer = None
    out_video_path = RESULTS_DIR / "adas_demo_output.mp4"
    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    paused = False
    idx = 0
    cached_frame = None
    cached_detections = []
    cached_latency = 0.0
    cached_fps = 0.0
    need_decode = True

    while True:
        # Tangani permintaan seek dari trackbar
        if seek_request["idx"] is not None and player.can_seek:
            idx = seek_request["idx"]
            seek_request["idx"] = None
            need_decode = True

        if need_decode or not paused:
            ret, frame = player.read_at(idx)
            if not ret:
                if player.can_seek and paused:
                    need_decode = False
                elif player.can_seek:
                    # Otomatis pause di frame terakhir agar mudah di-prev / restart
                    paused = True
                    idx = max(0, player.total_frames - 1)
                    need_decode = False
                    continue
                else:
                    break
            else:
                cached_frame = frame
                cached_detections, cached_latency, cached_fps = run_inference(
                    session, input_name, output_metas, cached_frame, args.conf
                )
                need_decode = False

                if player.can_seek:
                    trackbar_updating["flag"] = True
                    cv2.setTrackbarPos("Progress", WINDOW_NAME, idx)
                    trackbar_updating["flag"] = False

                # Simpan hanya saat frame baru benar-benar diproses
                annotated_for_save = draw_adas_hud(
                    cached_frame.copy(),
                    cached_detections,
                    cached_latency,
                    cached_fps,
                    paused=paused,
                    frame_idx=idx,
                    total_frames=player.total_frames,
                )
                if args.save:
                    if writer is None:
                        h, w = annotated_for_save.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_video_path), fourcc, 20.0, (w, h))
                    writer.write(annotated_for_save)

                if not paused and player.can_seek:
                    idx += 1

        if cached_frame is not None:
            display_frame = draw_adas_hud(
                cached_frame.copy(),
                cached_detections,
                cached_latency,
                cached_fps,
                paused=paused,
                frame_idx=min(idx, max(0, player.total_frames - 1)) if player.can_seek else 0,
                total_frames=player.total_frames,
            )
            cv2.imshow(WINDOW_NAME, display_frame)

        wait_ms = 30 if (paused or args.source.lower() == "test") else 1
        key = cv2.waitKeyEx(wait_ms)

        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("d"), ord("D"), 2555904, 83):  # D atau Panah Kanan
            if player.can_seek:
                paused = True
                idx = min(player.total_frames - 1, idx + 1)
                need_decode = True
        elif key in (ord("a"), ord("A"), 2424832, 81):  # A atau Panah Kiri
            if player.can_seek:
                paused = True
                idx = max(0, idx - 1)
                need_decode = True
        elif key in (ord("l"), ord("L")):  # Skip +30 frame
            if player.can_seek:
                idx = min(player.total_frames - 1, idx + 30)
                need_decode = True
        elif key in (ord("j"), ord("J")):  # Skip -30 frame
            if player.can_seek:
                idx = max(0, idx - 30)
                need_decode = True
        elif key in (ord("r"), ord("R")):  # Restart
            if player.can_seek:
                idx = 0
                paused = False
                need_decode = True

    player.release()
    if writer is not None:
        writer.release()
        print(f"[SUCCESS] Rekaman demo tersimpan di: {out_video_path}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()