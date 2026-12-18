"""
LANGKAH 4 - Program utama: deteksi + segmentasi buah secara real-time dari kamera.

Arahkan kamera ke buah (apel / pisang / jeruk). Program akan:
  - mewarnai piksel buah (mask segmentasi),
  - menggambar kotak dan menuliskan nama buah + tingkat keyakinan,
  - menampilkan ringkasan, misalnya "Terdeteksi: apel x1".

Jalankan:
  python realtime_segment.py                      # webcam laptop (kamera 0)
  python realtime_segment.py --source 1           # kamera USB lain
  python realtime_segment.py --source foto.jpg    # gambar -> hasil disimpan di outputs/
  python realtime_segment.py --source video.mp4   # video

Tombol (mode kamera/video):  q = keluar,  s = simpan screenshot ke outputs/
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


COLORS = {"apel": (40, 40, 220), "pisang": (0, 215, 255), "jeruk": (0, 140, 255)}  # BGR


def annotate(model, frame, conf, imgsz):
    """Jalankan model pada satu frame, gambar mask + kotak + label, kembalikan frame & daftar buah."""
    r = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    out = frame.copy()
    names = []
    if r.boxes is None or len(r.boxes) == 0:
        return out, names
    overlay = out.copy()
    polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
    # 1) mask: warnai piksel buah (transparan)
    for c, poly in zip(r.boxes.cls, polys):
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(overlay, [poly.astype(np.int32)], COLORS.get(r.names[int(c)], (255, 0, 255)))
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    # 2) kontur mask, kotak, dan label nama + keyakinan
    for box, c, s, poly in zip(r.boxes.xyxy.int().tolist(), r.boxes.cls, r.boxes.conf, polys):
        name = r.names[int(c)]
        names.append(name)
        col = COLORS.get(name, (255, 0, 255))
        if poly is not None and len(poly) >= 3:
            cv2.polylines(out, [poly.astype(np.int32)], True, col, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        label = f"{name} {float(s):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + 8)
        cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 8, ty), col, -1)
        cv2.putText(out, label, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out, names


def draw_header(img, names, fps=None):
    """Tambahkan bar ringkasan di ATAS gambar (tidak menutupi hasil)."""
    cnt = Counter(names)
    text = "Terdeteksi: " + (", ".join(f"{k} x{v}" for k, v in cnt.items()) if cnt else "-")
    if fps is not None:
        text += f"   |   {fps:4.1f} FPS"
    img = cv2.copyMakeBorder(img, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(img, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "models" / "buah_seg.pt"))
    p.add_argument("--source", default="0", help="indeks kamera, atau path gambar/video")
    p.add_argument("--conf", type=float, default=0.4, help="ambang keyakinan minimum")
    p.add_argument("--imgsz", type=int, default=320)
    args = p.parse_args()

    model = YOLO(args.weights)
    outdir = ROOT / "outputs"
    outdir.mkdir(exist_ok=True)

    # Mode gambar tunggal
    src = Path(args.source)
    if src.suffix.lower() in IMG_EXT:
        frame = cv2.imread(str(src))
        out, names = annotate(model, frame, args.conf, args.imgsz)
        out = draw_header(out, names)
        dst = outdir / f"hasil_{src.stem}.jpg"
        cv2.imwrite(str(dst), out)
        print("Buah terdeteksi:", dict(Counter(names)) or "tidak ada")
        print("Hasil disimpan:", dst)
        return

    # Mode kamera / video
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Tidak bisa membuka sumber: {args.source}")
    fps, t_prev = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, names = annotate(model, frame, args.conf, args.imgsz)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        out = draw_header(out, names, fps)
        cv2.imshow("Segmentasi Buah - tekan q untuk keluar", out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            dst = outdir / f"screenshot_{int(now)}.jpg"
            cv2.imwrite(str(dst), out)
            print("Disimpan:", dst)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
