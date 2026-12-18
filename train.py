"""
LANGKAH 2 - Training (fine-tuning) model segmentasi YOLO11n-seg.

Metode : Transfer learning. Mulai dari bobot YOLO11n-seg yang sudah dilatih pada
         COCO (80 kelas), lalu dilatih ulang (fine-tune) agar khusus mengenali
         3 kelas: apel, pisang, jeruk.
           - Bobot kelas apple/banana/orange diwariskan dari model pretrained
             (cls_remap, cocok karena nama kelas di data.yaml sama dengan COCO).
           - Backbone (layer 0-9) DIBEKUKAN: hanya neck + head yang belajar.
             Ini mencegah "catastrophic forgetting" karena datanya sedikit,
             dan membuat training di CPU lebih cepat.
Keluaran: models/buah_seg.pt  (bobot terbaik, nama kelas sudah bahasa Indonesia)
          runs/segment/buah/   (grafik loss, metrik, contoh prediksi)

Jalankan:  python train.py            (CPU, sekitar 1-1,5 jam di laptop)
           python train.py --epochs 50 --imgsz 640 --device 0   (bila ada GPU)
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "yolo11n-seg.pt"), help="bobot awal (pretrained)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "dataset" / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        optimizer="SGD",
        lr0=0.002,            # learning rate kecil: bobot awal sudah bagus, cukup disesuaikan
        momentum=0.9,
        warmup_epochs=0,      # tanpa warmup: warmup bawaan (bias lr 0.1) merusak bobot pretrained
        warmup_bias_lr=0.0,
        freeze=10,            # bekukan backbone (layer 0-9)
        cls_remap=True,       # warisi bobot kelas pretrained yg namanya sama (apple/banana/orange)
        patience=8,           # early stopping bila mAP val tidak membaik 8 epoch
        seed=42,
        project=str(ROOT / "runs" / "segment"),
        name="buah",
        exist_ok=True,
        plots=True,
    )

    best = ROOT / "runs" / "segment" / "buah" / "weights" / "best.pt"
    dst = ROOT / "models" / "buah_seg.pt"
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(best, dst)
    rename_classes(dst, {0: "apel", 1: "pisang", 2: "jeruk"})
    print("Model terbaik disimpan ke", dst)


def rename_classes(weights, names):
    """Ganti nama kelas di file bobot (apple -> apel, dst.) agar program menampilkan bahasa Indonesia."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        if ckpt.get(key) is not None:
            ckpt[key].names = names
    if isinstance(ckpt.get("train_args"), dict):
        ckpt["train_args"]["names"] = names
    torch.save(ckpt, weights)


if __name__ == "__main__":
    main()
