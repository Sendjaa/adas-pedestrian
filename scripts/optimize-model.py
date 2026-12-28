import inspect
import sys
from pathlib import Path
import onnx
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

# Kunci path ke folder utama proyek (adas-pedestrian) & folder scripts
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
sys.path.append(str(SCRIPTS_DIR))

from train_finetune import build_mobilenet_ssd

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "mobilenet_ssd_pedestrian_best.pth"
OPTIMIZED_DIR = PROJECT_ROOT / "models" / "optimized"
INPUT_SIZE = 300
NUM_CLASSES = 2  # 0: Background, 1: Pedestrian


def export_to_onnx_fp32(model, output_path: Path):
    """Mengekspor model PyTorch ke format standar ONNX FP32 menggunakan TorchScript exporter."""
    model.eval()
    dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)

    print(f"[INFO] Mengekspor model ke ONNX FP32: {output_path}")

    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["boxes", "labels", "scores"],
        "dynamic_axes": {
            "boxes": {0: "num_detections"},
            "labels": {0: "num_detections"},
            "scores": {0: "num_detections"},
        },
    }

    # Matikan dynamo exporter pada PyTorch versi baru agar NMS torchvision berjalan lancar
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        **export_kwargs,
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("[SUCCESS] Model ONNX FP32 valid dan tersimpan.")


def convert_to_fp16(fp32_path: Path, fp16_path: Path):
    """Kompresi bobot internal dari 32-bit (FP32) menjadi 16-bit (FP16)."""
    print(f"[INFO] Mengonversi FP32 -> FP16: {fp16_path}")
    model_fp32 = onnx.load(str(fp32_path))
    model_fp16 = float16.convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        op_block_list=["Cast", "Resize", "NonMaxSuppression", "TopK", "ScatterND", "GatherND"],
    )
    onnx.save(model_fp16, str(fp16_path))
    print("[SUCCESS] Model ONNX FP16 berhasil dibuat.")


def convert_to_int8(fp32_path: Path, int8_path: Path):
    """Kuantisasi dinamis ke bilangan bulat 8-bit (INT8) pada layer Conv & MatMul."""
    print(f"[INFO] Menerapkan Dynamic Quantization INT8: {int8_path}")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul"],
    )
    print("[SUCCESS] Model ONNX INT8 berhasil dibuat.")


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan di {CHECKPOINT_PATH}."
        )

    OPTIMIZED_DIR.mkdir(parents=True, exist_ok=True)

    # Muat arsitektur dan bobot hasil training ke CPU
    model = build_mobilenet_ssd(NUM_CLASSES)
    state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    print(f"[INFO] Bobot .pth berhasil dimuat dari {CHECKPOINT_PATH}")

    fp32_path = OPTIMIZED_DIR / "mobilenet_ssd_fp32.onnx"
    fp16_path = OPTIMIZED_DIR / "mobilenet_ssd_fp16.onnx"
    int8_path = OPTIMIZED_DIR / "mobilenet_ssd_int8.onnx"

    export_to_onnx_fp32(model, fp32_path)
    convert_to_fp16(fp32_path, fp16_path)
    convert_to_int8(fp32_path, int8_path)

    print(f"\n[DONE] Ketiga model ONNX berhasil dibuat di {OPTIMIZED_DIR}")


if __name__ == "__main__":
    main()