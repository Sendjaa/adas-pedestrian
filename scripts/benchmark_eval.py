import csv
import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from tqdm import tqdm

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OPTIMIZED_DIR = PROJECT_ROOT / "models" / "optimized"
RESULTS_DIR = PROJECT_ROOT / "results"

INPUT_SIZE = 300
CONF_THRESHOLD = 0.05  # Standar evaluasi mAP agar seluruh kurva Precision-Recall terhitung
IOU_THRESHOLD = 0.50   # Standar mAP@0.5
WARMUP_RUNS = 10


def preprocess_image(img_path: Path):
    img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = img.size

    img_resized = img.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    img_np = np.asarray(img_resized, dtype=np.float32) / 255.0
    img_chw = np.transpose(img_np, (2, 0, 1))
    input_tensor = np.expand_dims(img_chw, axis=0)
    return input_tensor, orig_w, orig_h


def compute_iou(box_pred: np.ndarray, boxes_gt: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box_pred[0], boxes_gt[:, 0])
    y1 = np.maximum(box_pred[1], boxes_gt[:, 1])
    x2 = np.minimum(box_pred[2], boxes_gt[:, 2])
    y2 = np.minimum(box_pred[3], boxes_gt[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_pred = (box_pred[2] - box_pred[0]) * (box_pred[3] - box_pred[1])
    area_gt = (boxes_gt[:, 2] - boxes_gt[:, 0]) * (boxes_gt[:, 3] - boxes_gt[:, 1])
    union_area = area_pred + area_gt - inter_area + 1e-6

    return inter_area / union_area


def compute_ap50(detections: list, gt_dict: dict, total_gt: int) -> float:
    if len(detections) == 0 or total_gt == 0:
        return 0.0

    detections.sort(key=lambda x: x["score"], reverse=True)

    tp = np.zeros(len(detections), dtype=np.float32)
    fp = np.zeros(len(detections), dtype=np.float32)

    for idx, det in enumerate(detections):
        file_name = det["file_name"]
        pred_box = det["box"]
        gt_entry = gt_dict[file_name]
        gt_boxes = gt_entry["boxes"]

        if len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = compute_iou(pred_box, gt_boxes)
        best_gt_idx = int(np.argmax(ious))
        best_iou = ious[best_gt_idx]

        if best_iou >= IOU_THRESHOLD and not gt_entry["matched"][best_gt_idx]:
            tp[idx] = 1.0
            gt_entry["matched"][best_gt_idx] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)

    recalls = cum_tp / total_gt
    precisions = cum_tp / (cum_tp + cum_fp + 1e-6)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    changing_points = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[changing_points + 1] - mrec[changing_points]) * mpre[changing_points + 1])
    return float(ap * 100.0)


def parse_onnx_outputs(outputs: list, output_metas: list):
    """Memetakan boxes, labels, dan scores secara otomatis berdasarkan tipe & dimensi tensor."""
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


def evaluate_onnx_model(model_name: str, model_path: Path, test_img_dir: Path, annotations: list):
    file_size_mb = model_path.stat().st_size / (1024 * 1024)

    available_providers = ort.get_available_providers()
    providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available_providers]

    session = ort.InferenceSession(str(model_path), providers=providers)
    input_name = session.get_inputs()[0].name
    output_metas = session.get_outputs()

    dummy_input = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for _ in range(WARMUP_RUNS):
        session.run(None, {input_name: dummy_input})

    gt_dict = {}
    total_gt_boxes = 0
    for rec in annotations:
        boxes = np.array(rec["boxes"], dtype=np.float32)
        gt_dict[rec["file_name"]] = {
            "boxes": boxes,
            "matched": np.zeros(len(boxes), dtype=bool),
        }
        total_gt_boxes += len(boxes)

    all_detections = []
    latencies_ms = []
    max_score_seen = 0.0

    for rec in tqdm(annotations, desc=f"Evaluasi {model_name}"):
        file_name = rec["file_name"]
        img_path = test_img_dir / file_name
        if not img_path.exists():
            continue

        input_tensor, orig_w, orig_h = preprocess_image(img_path)

        t_start = time.perf_counter()
        outputs = session.run(None, {input_name: input_tensor})
        t_end = time.perf_counter()
        latencies_ms.append((t_end - t_start) * 1000.0)

        boxes, labels, scores = parse_onnx_outputs(outputs, output_metas)

        if len(scores) > 0:
            max_score_seen = max(max_score_seen, float(np.max(scores)))

        scale_x = orig_w / INPUT_SIZE
        scale_y = orig_h / INPUT_SIZE

        for box, label, score in zip(boxes, labels, scores):
            if label == 1 and score >= CONF_THRESHOLD:
                scaled_box = np.array([
                    box[0] * scale_x,
                    box[1] * scale_y,
                    box[2] * scale_x,
                    box[3] * scale_y,
                ], dtype=np.float32)
                all_detections.append({
                    "file_name": file_name,
                    "box": scaled_box,
                    "score": float(score),
                })

    avg_latency = float(np.mean(latencies_ms))
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
    map50 = compute_ap50(all_detections, gt_dict, total_gt_boxes)

    sample_gt = annotations[0]["boxes"][0] if annotations and annotations[0]["boxes"] else []
    sample_pred = all_detections[0]["box"].round(1).tolist() if all_detections else []
    print(f"  -> [{model_name}] Max Score: {max_score_seen:.4f} | Total Prediksi: {len(all_detections)} | Contoh GT: {sample_gt} | Contoh Pred: {sample_pred}")

    return {
        "Model": model_name,
        "Provider": providers[0].replace("ExecutionProvider", ""),
        "Size_MB": round(file_size_mb, 2),
        "Latency_ms": round(avg_latency, 2),
        "FPS": round(fps, 2),
        "Max_Score": round(max_score_seen, 4),
        "mAP_50_pct": round(map50, 2),
    }


def main():
    test_ann_file = DATA_DIR / "annotations" / "test_annotations.json"
    test_img_dir = DATA_DIR / "images" / "test"

    if not test_ann_file.exists():
        raise FileNotFoundError(f"File anotasi test tidak ditemukan di {test_ann_file}")

    with open(test_ann_file, "r") as f:
        annotations = json.load(f)

    models_to_test = [
        ("ONNX-FP32 (Baseline)", OPTIMIZED_DIR / "mobilenet_ssd_fp32.onnx"),
        ("ONNX-FP16 (Half)", OPTIMIZED_DIR / "mobilenet_ssd_fp16.onnx"),
        ("ONNX-INT8 (Quantized)", OPTIMIZED_DIR / "mobilenet_ssd_int8.onnx"),
    ]

    print(f"[INFO] Memulai benchmark pada {len(annotations)} gambar dataset TEST...\n")
    results = []

    for model_name, model_path in models_to_test:
        if not model_path.exists():
            continue
        try:
            metrics = evaluate_onnx_model(model_name, model_path, test_img_dir, annotations)
            results.append(metrics)
        except Exception as e:
            print(f"[WARN] {model_name} dilewati pada perangkat ini ({type(e).__name__}).")

    print("\n" + "=" * 90)
    print(f"{'Model Variant':<24} | {'Device':<6} | {'Size (MB)':<9} | {'Latency (ms)':<12} | {'FPS':<7} | {'MaxScore':<8} | {'mAP@0.5 (%)':<11}")
    print("-" * 90)
    for r in results:
        print(
            f"{r['Model']:<24} | {r['Provider']:<6} | {r['Size_MB']:<9.2f} | "
            f"{r['Latency_ms']:<12.2f} | {r['FPS']:<7.2f} | {r['Max_Score']:<8.4f} | {r['mAP_50_pct']:<11.2f}"
        )
    print("=" * 90)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "benchmark_results.csv"
    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[SUCCESS] Hasil benchmark tersimpan di: {csv_path}")


if __name__ == "__main__":
    main()