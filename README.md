# ADAS Pedestrian Detection

Sistem deteksi pejalan kaki untuk Advanced Driver Assistance System (ADAS) berbasis **SSDLite MobileNetV3 Large** (torchvision). Model di-fine-tune untuk 2 kelas (`0: background`, `1: pedestrian`), lalu diekspor ke ONNX (FP32, FP16, INT8) untuk inferensi real-time dengan ONNX Runtime dan HUD peringatan risiko tabrakan.

## Fitur

- Persiapan dataset dari ekspor Roboflow (format COCO) ke format terstruktur `images/` + `annotations/*.json`.
- Fine-tuning `ssdlite320_mobilenet_v3_large` dari bobot COCO pretrained (hanya kepala klasifikasi 2 kelas yang diinisialisasi ulang).
- Ekspor & optimasi model: ONNX FP32, FP16 (half precision), dan INT8 (dynamic quantization).
- Benchmark otomatis: ukuran model, latency, FPS, dan mAP@0.5.
- Demo real-time dengan dukungan gambar test, file video, webcam, kontrol play/pause dan seek, serta status risiko `SAFE` / `CAUTION` / `DANGER`.

## Struktur Proyek

```
adas-pedestrian/
├── data/
│   ├── kitti-1/                  # Dataset mentah (ekspor Roboflow COCO) - tidak di-commit
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   ├── processed/                # Hasil scripts/dataset.py - tidak di-commit
│   │   ├── images/{train,val,test}/
│   │   └── annotations/{train,val,test}_annotations.json
│   └── videos/                   # Video uji dashboard - tidak di-commit
├── models/
│   ├── checkpoints/              # .pth hasil training - tidak di-commit
│   └── optimized/                # .onnx FP32/FP16/INT8 - tidak di-commit
├── results/
│   ├── benchmark_results.csv
│   └── adas_demo_output.mp4      # Output --save - tidak di-commit
├── scripts/
│   ├── dataset.py
│   ├── train_finetune.py
│   ├── optimize-model.py
│   ├── benchmark_eval.py
│   └── realtime_adas_demo.py
├── .gitignore
└── README.md
```

## Kebutuhan

- Python 3.11
- Paket Python:

```bash
pip install torch torchvision onnx onnxruntime onnxconverter-common opencv-python numpy pillow tqdm
```

Untuk GPU, pasang `torch`/`torchvision` sesuai versi CUDA dan gunakan `onnxruntime-gpu` sebagai pengganti `onnxruntime`.

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision onnx onnxruntime onnxconverter-common opencv-python numpy pillow tqdm
```

## 1. Menyiapkan Dataset

Letakkan ekspor dataset Roboflow (format COCO) di `data/kitti-1/` dengan struktur:

```
data/kitti-1/
├── train/  (_annotations.coco.json + gambar)
├── valid/  (_annotations.coco.json + gambar)
└── test/   (_annotations.coco.json + gambar)
```

Kelas yang diambil adalah `3` (Pedestrian) dan `4` (Person_sitting). Jalankan:

```bash
python scripts/dataset.py
```

Script akan menyalin gambar dan membuat `data/processed/images/{train,val,test}` beserta anotasi JSON. Hanya gambar yang memiliki minimal satu bounding box pejalan kaki yang disertakan.

## 2. Training / Fine-Tuning

```bash
python scripts/train_finetune.py
```

Konfigurasi di `scripts/train_finetune.py`:

| Parameter | Nilai |
|---|---|
| Input size | 300×300 |
| Batch size | 8 |
| Epoch | 15 |
| Learning rate | 1e-3 (AdamW + CosineAnnealingLR) |
| Num classes | 2 |

Checkpoint terbaik berdasarkan validation loss disimpan ke `models/checkpoints/mobilenet_ssd_pedestrian_best.pth`.

## 3. Ekspor & Optimasi Model

```bash
python scripts/optimize-model.py
```

Menghasilkan:

- `models/optimized/mobilenet_ssd_fp32.onnx` (baseline, opset 17)
- `models/optimized/mobilenet_ssd_fp16.onnx` (konversi float16)
- `models/optimized/mobilenet_ssd_int8.onnx` (dynamic quantization Conv + MatMul)

## 4. Benchmark Evaluasi

```bash
python scripts/benchmark_eval.py
```

Mengevaluasi model-model ONNX pada `data/processed/images/test` dengan `test_annotations.json` (mAP@0.5, threshold confidence 0.05, IoU 0.5, 10 warmup run) dan menyimpan hasil ke `results/benchmark_results.csv`.

Contoh hasil terakhir (CPU):

| Model | Provider | Size (MB) | Latency (ms) | FPS | mAP@0.5 (%) |
|---|---|---|---|---|---|
| ONNX-FP32 (Baseline) | CPU | 8.57 | 22.38 | 44.69 | 19.98 |
| ONNX-INT8 (Quantized) | CPU | 4.10 | 118.66 | 8.43 | 1.08 |

Model yang tidak didukung provider pada perangkat akan dilewati.

## 5. Demo Real-Time

```bash
# Simulasi dashcam dari 202 gambar test KITTI
python scripts/realtime_adas_demo.py --source test

# Video file
python scripts/realtime_adas_demo.py --source data/videos/dashcam.mp4 --conf 0.45

# Webcam
python scripts/realtime_adas_demo.py --source 0

# Simpan hasil ke results/adas_demo_output.mp4
python scripts/realtime_adas_demo.py --source data/videos/dashcam.mp4 --save

# Ganti model (mis. FP16)
python scripts/realtime_adas_demo.py --model models/optimized/mobilenet_ssd_fp16.onnx
```

### Argumen

| Argumen | Default | Keterangan |
|---|---|---|
| `--source` | `test` | `test`, indeks webcam (`0`), atau path file video |
| `--model` | `models/optimized/mobilenet_ssd_fp32.onnx` | Path model `.onnx` |
| `--conf` | `0.45` | Ambang confidence score |
| `--save` | nonaktif | Simpan video hasil anotasi ke `results/adas_demo_output.mp4` |

### Kontrol Keyboard

| Tombol | Fungsi |
|---|---|
| `SPACE` | Play / Pause |
| `A` / `D` (atau panah kiri/kanan) | Frame sebelumnya / berikutnya |
| `J` / `L` | Mundur / maju 30 frame |
| `R` | Restart dari awal |
| `Q` / `ESC` | Keluar |

### Logika Risiko

Untuk setiap deteksi, rasio tinggi bounding box terhadap tinggi frame (`height_ratio`) dan posisi horizontal terhadap jalur kendaraan (25%–75% lebar frame) dipakai:

- **DANGER** (merah): `height_ratio >= 0.35` dan berada di jalur kendaraan
- **CAUTION** (kuning): `height_ratio >= 0.20`, atau `height_ratio >= 0.15` di jalur kendaraan
- **SAFE** (hijau): selain kondisi di atas

Filter false positive: rasio aspek tinggi/lebar 1.25–3.8, `height_ratio` 0.07–0.85, dan posisi bawah box minimal 40% tinggi frame.

## 6. Dashboard Flask untuk demo live

Gunakan webcam laptop, webcam USB, atau dashcam yang terbaca di Windows sebagai
kamera. Untuk demo dalam ruangan, arahkan kamera ke area peserta berjalan.
Windows Camera dapat dipakai untuk mengecek sumber gambar. Tutup aplikasi
tersebut sebelum menjalankan dashboard agar perangkat tersedia.

Pasang dependensi dashboard pada Python 3.11, lalu jalankan dari folder proyek.
Ganti lokasi model dan indeks kamera sesuai perangkat yang akan dipakai.

```powershell
py -3.11 -m pip install Flask opencv-python numpy onnxruntime
py -3.11 scripts/realtime_adas_web.py --model "C:\lokasi\model_fp32.onnx" --source 0
```

Buka **http://127.0.0.1:5000** pada laptop dan pilih **Layar penuh** saat
menampilkan video di proyektor. Jika sumber yang tampil adalah kamera bawaan
laptop, coba indeks kamera USB lain, misalnya `--source 1`. Jika port 5000
sedang digunakan, pilih port lain lewat `--port`.

Untuk cadangan, hentikan sesi kamera dengan Ctrl+C dan jalankan kembali
dashboard dengan file MP4. Browser menampilkan **REPLAY** dan menyediakan
tombol **Putar ulang** setelah rekaman selesai.

```powershell
py -3.11 scripts/realtime_adas_web.py --model "C:\lokasi\model_fp32.onnx" --source "data\videos\dashcam.mp4"
```

Saat kamera terputus, dashboard menampilkan **SIGNAL LOST** dan mencoba
menyambung kembali. Simulasi risiko memakai posisi dan ukuran kotak deteksi.
Angka latensi dan FPS di panel diukur dari inferensi model.

## Catatan

- Folder `data/`, bobot model (`*.pth`, `*.onnx`), dan video output diabaikan oleh git.
- Model dilatih hanya untuk kelas pejalan kaki, bukan kendaraan atau rambu lalu lintas.
