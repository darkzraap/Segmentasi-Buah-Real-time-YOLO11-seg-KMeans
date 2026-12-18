"""
LANGKAH 3 - Evaluasi model pada data validasi (data yang TIDAK dipakai saat training).

Menghasilkan:
  results/metrics.json          : mAP box & mask, precision, recall, per kelas, kecepatan
  results/comparison_grid.jpg   : Gambar asli | Ground truth | K-Means | YOLO-seg
  results/predictions/*.jpg     : contoh prediksi YOLO-seg
  runs/segment/eval/            : kurva PR & confusion matrix dari Ultralytics

Jalankan:  python evaluate.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from kmeans_segment import colorize, kmeans_segment
from realtime_segment import annotate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
RES = ROOT / "results"
IMGSZ = 320
COLORS = [(40, 40, 230), (40, 220, 240), (30, 150, 255)]  # BGR: apel merah, pisang kuning, jeruk oranye


def gt_masks(img_path, shape):
    """Baca label YOLO-seg -> (mask gabungan, daftar (kelas, mask))."""
    h, w = shape[:2]
    lbl = DATA / "labels" / "val" / (img_path.stem + ".txt")
    union = np.zeros((h, w), np.uint8)
    objs = []
    for line in lbl.read_text().split("\n"):
        if not line.strip():
            continue
        v = line.split()
        pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        union |= m
        objs.append((int(v[0]), m))
    return union, objs


def pred_union(r, shape):
    m = np.zeros(shape[:2], np.uint8)
    if r.masks is not None:
        for poly in r.masks.xy:
            if len(poly) >= 3:
                cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    return m


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    uni = np.logical_or(a, b).sum()
    return inter / uni if uni else 1.0


def draw_gt(img, objs, names):
    out = img.copy()
    for c, m in objs:
        color = np.array(COLORS[c], np.uint8)
        out[m > 0] = (0.45 * out[m > 0] + 0.55 * color).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, COLORS[c], 2)
    return out


def plot_confusion(matrix, labels, dst):
    """Confusion matrix ternormalisasi per kolom (kelas sebenarnya). matrix[pred, true]."""
    labels = labels + ["background"]
    norm = matrix / np.maximum(matrix.sum(0, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j] > 0:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Kelas sebenarnya (ground truth)")
    ax.set_ylabel("Prediksi model")
    fig.colorbar(im, fraction=0.046)
    plt.tight_layout()
    plt.savefig(dst, dpi=150)
    plt.close(fig)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "buah_seg.pt"))
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    (RES / "predictions").mkdir(exist_ok=True)
    model = YOLO(args.weights)
    names = model.names

    # 1. Metrik standar (mAP) dengan validator Ultralytics
    m = model.val(data=str(DATA / "data.yaml"), imgsz=IMGSZ, split="val", device="cpu",
                  project=str(ROOT / "runs" / "segment"), name="eval", exist_ok=True, plots=True, verbose=False)
    plot_confusion(m.confusion_matrix.matrix, [names[i] for i in sorted(names)], RES / "confusion_matrix.png")
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[names[int(c)]] = {
            "box_mAP50": float(m.box.ap50[i]), "mask_mAP50": float(m.seg.ap50[i]),
            "box_mAP50_95": float(m.box.ap[i]), "mask_mAP50_95": float(m.seg.ap[i]),
        }

    # 2. IoU foreground per gambar: YOLO-seg vs K-Means (oracle: klaster terbaik dipilih memakai GT)
    imgs = sorted((DATA / "images" / "val").glob("*.jpg"))
    yolo_ious, km_ious, times = [], [], []
    samples = []
    for k, p in enumerate(imgs):
        img = cv2.imread(str(p))
        gt, objs = gt_masks(p, img.shape)
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=IMGSZ, conf=0.4, verbose=False)[0]
        times.append((time.perf_counter() - t0) * 1000)
        yolo_ious.append(iou(pred_union(r, img.shape), gt))
        km = kmeans_segment(img, k=4)
        km_ious.append(max(iou(km == c, gt) for c in range(km.max() + 1)))
        if gt.mean() > 0.06 and len(samples) < 6:  # contoh dengan buah yang cukup besar
            samples.append((p, img, objs, km, r))
        if k < 12:
            cv2.imwrite(str(RES / "predictions" / p.name), annotate(model, img, 0.4, IMGSZ)[0])
        print(f"\r  evaluasi IoU {k + 1}/{len(imgs)}", end="")
    print()

    metrics = {
        "n_val_images": len(imgs),
        "box": {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)},
        "mask": {"precision": float(m.seg.mp), "recall": float(m.seg.mr), "mAP50": float(m.seg.map50), "mAP50_95": float(m.seg.map)},
        "per_class": per_class,
        "foreground_iou": {"yolo_seg": float(np.mean(yolo_ious)), "kmeans_oracle": float(np.mean(km_ious))},
        "inference_ms_cpu": float(np.median(times[3:])),
    }
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # 3. Grid perbandingan kualitatif
    rows = len(samples)
    fig, ax = plt.subplots(rows, 4, figsize=(13, 2.5 * rows), gridspec_kw={"wspace": 0.03, "hspace": 0.06})
    titles = ["Gambar asli", "Ground truth (label manusia)", "K-Means (ML klasik, k=4)", "YOLO-seg (deep learning)"]
    for i, (p, img, objs, km, r) in enumerate(samples):
        panels = [img, draw_gt(img, objs, names), colorize(km, img), annotate(model, img, 0.4, IMGSZ)[0]]
        for j, pan in enumerate(panels):
            ax[i, j].imshow(cv2.cvtColor(cv2.resize(pan, (400, 300)), cv2.COLOR_BGR2RGB))
            ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(titles[j], fontsize=11)
    plt.savefig(RES / "comparison_grid.jpg", dpi=110, bbox_inches="tight")
    print("Selesai. Lihat folder", RES)


if __name__ == "__main__":
    main()
