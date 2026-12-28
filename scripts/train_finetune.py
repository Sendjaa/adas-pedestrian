import json
from functools import partial
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from tqdm import tqdm

# Konfigurasi Path & Hyperparameter
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"

INPUT_SIZE = 300
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 1e-3
NUM_CLASSES = 2  # 0: Background, 1: Pedestrian


class PedestrianDataset(Dataset):
    def __init__(self, img_dir: Path, ann_file: Path):
        self.img_dir = img_dir
        with open(ann_file, "r") as f:
            self.annotations = json.load(f)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        record = self.annotations[idx]
        img_path = self.img_dir / record["file_name"]
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size

        img_resized = F.resize(img, [INPUT_SIZE, INPUT_SIZE])
        img_tensor = F.to_tensor(img_resized)

        scale_x = INPUT_SIZE / orig_w
        scale_y = INPUT_SIZE / orig_h

        scaled_boxes = [
            [b[0] * scale_x, b[1] * scale_y, b[2] * scale_x, b[3] * scale_y]
            for b in record["boxes"]
        ]

        target = {
            "boxes": torch.tensor(scaled_boxes, dtype=torch.float32),
            "labels": torch.tensor(record["labels"], dtype=torch.int64)
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_mobilenet_ssd(num_classes: int):
    # weights_backbone=None keeps reduce_tail=True to match weights="DEFAULT"
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
    )
    model.transform.min_size = (INPUT_SIZE,)
    model.transform.max_size = INPUT_SIZE
    return model


@torch.no_grad()
def evaluate_val_loss(model, val_loader, device):
    """Menghitung validation loss tanpa memperbarui bobot maupun statistik BatchNorm."""
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()

    total_val_loss = 0.0
    for images, targets in val_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_val_loss += losses.item()

    return total_val_loss / max(len(val_loader), 1)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Menggunakan perangkat: {device}")
    if device.type == "cpu":
        print("[WARN] GPU tidak terdeteksi. Training berjalan di CPU.")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    num_workers = 2 if device.type == "cuda" else 0

    train_dataset = PedestrianDataset(
        DATA_DIR / "images/train",
        DATA_DIR / "annotations/train_annotations.json"
    )
    val_dataset = PedestrianDataset(
        DATA_DIR / "images/val",
        DATA_DIR / "annotations/val_annotations.json"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn
    )

    model = create_pedestrian_model(NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            running_train_loss += losses.item()
            pbar.set_postfix(train_loss=f"{losses.item():.4f}")

        scheduler.step()
        avg_train_loss = running_train_loss / len(train_loader)
        avg_val_loss = evaluate_val_loss(model, val_loader, device)

        print(f"[EPOCH {epoch}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Simpan checkpoint berdasarkan Val Loss terendah
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = CHECKPOINT_DIR / "mobilenet_ssd_pedestrian_best.pth"
            torch.save(model.state_dict(), save_path)
            print(f"[INFO] Checkpoint terbaik diperbarui (Val Loss: {best_val_loss:.4f})")

def create_pedestrian_model(num_classes: int = 2):
    """Inisialisasi model 2-kelas dari bobot COCO pretrained (0: background, 1: person)."""
    model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    model.transform.min_size = (INPUT_SIZE,)
    model.transform.max_size = INPUT_SIZE

    old_cls_head = model.head.classification_head
    in_channels = [block[0][0].in_channels for block in old_cls_head.module_list]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)

    new_cls_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )

    with torch.no_grad():
        for old_block, new_block, n_anc in zip(
            old_cls_head.module_list, new_cls_head.module_list, num_anchors
        ):
            new_block[0].load_state_dict(old_block[0].state_dict())

            old_conv = old_block[1]
            new_conv = new_block[1]

            old_w = old_conv.weight.view(n_anc, 91, *old_conv.weight.shape[1:])
            new_conv.weight.copy_(old_w[:, :num_classes, ...].reshape_as(new_conv.weight))

            old_b = old_conv.bias.view(n_anc, 91)
            new_conv.bias.copy_(old_b[:, :num_classes].reshape_as(new_conv.bias))

    model.head.classification_head = new_cls_head
    return model
    

if __name__ == "__main__":
    train()