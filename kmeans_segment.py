"""
PEMBANDING - Segmentasi dengan Machine Learning klasik: K-Means Clustering.

K-Means adalah algoritma *unsupervised* (tanpa label). Setiap piksel diwakili
oleh vektor fitur [L, a, b, x, y] (warna di ruang CIELAB + posisi), lalu
dikelompokkan menjadi K klaster. Piksel dengan warna & lokasi mirip akan
masuk klaster yang sama -> gambar terbagi menjadi K wilayah.

Kelemahan: K-Means hanya memisahkan wilayah; ia TIDAK TAHU wilayah mana yang
"apel" dan tidak bisa membedakan apel merah dengan kain merah. Inilah alasan
kita memakai deep learning (YOLO-seg) yang belajar dari data berlabel.

Jalankan:  python kmeans_segment.py --source foto.jpg --k 4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent


def kmeans_segment(img_bgr, k=4, max_side=160, spatial_weight=0.5, seed=0):
    """Kembalikan peta label (H, W) hasil K-Means pada fitur warna Lab + posisi."""
    h, w = img_bgr.shape[:2]
    s = max_side / max(h, w)
    small = cv2.resize(img_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    yy, xx = np.mgrid[0:sh, 0:sw]
    pos = np.stack([xx.ravel() / sw, yy.ravel() / sh], 1).astype(np.float32) * 255 * spatial_weight
    feats = np.concatenate([lab, pos], 1)
    labels = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(feats).reshape(sh, sw)
    return cv2.resize(labels.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


def colorize(labels, img_bgr, alpha=0.55):
    rng = np.random.default_rng(1)
    palette = rng.integers(40, 255, (labels.max() + 1, 3), dtype=np.uint8)
    return cv2.addWeighted(img_bgr, 1 - alpha, palette[labels], alpha, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--k", type=int, default=4)
    args = p.parse_args()
    img = cv2.imread(args.source)
    out = colorize(kmeans_segment(img, args.k), img)
    dst = ROOT / "outputs" / f"kmeans_{Path(args.source).stem}.jpg"
    dst.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(dst), out)
    print("Hasil disimpan:", dst)


if __name__ == "__main__":
    main()
