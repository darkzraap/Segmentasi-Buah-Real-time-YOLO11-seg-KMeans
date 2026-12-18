"""
LANGKAH 1 - Menyiapkan dataset segmentasi buah (apel, pisang, jeruk) dari COCO 2017.

Dataset : Microsoft COCO 2017 (Lin et al., 2014) - benchmark standar untuk deteksi
          & segmentasi instance. Setiap objek dianotasi manual oleh manusia
          dengan POLIGON yang mengikuti tepi objek.
          Kelas yang dipakai: apple (id 53), banana (id 52), orange (id 55).

Sumber file (mirror Hugging Face, karena server images.cocodataset.org lambat):
  - annotations_trainval2017.zip  : file anotasi RESMI COCO (salinan identik)
  - val2017   (parquet)           : seluruh 5.000 gambar validasi COCO 2017
  - train2017 shard 1-3 dari 10 (parquet): ~35.000 gambar training COCO 2017

Yang dilakukan:
  1. Mengunduh 3 file di atas (bisa dilanjutkan bila koneksi putus).
  2. Memilih gambar yang berisi apel / pisang / jeruk.
  3. Mengubah poligon COCO ke format label YOLO-seg:
        <id_kelas> x1 y1 x2 y2 ... xn yn      (koordinat dinormalisasi 0..1)
  4. Split train/val mengikuti split RESMI COCO (train2017 / val2017).
  5. Menulis dataset/data.yaml dan dataset/stats.json.

Jalankan:  python prepare_dataset.py
"""
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "downloads"
DATASET = ROOT / "dataset"
HF = "https://huggingface.co/datasets"
FILES = {
    "annotations_trainval2017.zip": f"{HF}/pcuenq/coco-2017-mirror/resolve/main/annotations_trainval2017.zip",
    "coco_val.parquet": f"{HF}/NaiveDev/coco-2017-instance/resolve/main/data/validation-00000-of-00001-1337ddb8016ea5b1.parquet",
    "coco_train0.parquet": f"{HF}/NaiveDev/coco-2017-instance/resolve/main/data/train-00000-of-00010-9a575fb156de9a18.parquet",
    "coco_train1.parquet": f"{HF}/NaiveDev/coco-2017-instance/resolve/main/data/train-00001-of-00010-38b3b9e1c9466951.parquet",
    "coco_train2.parquet": f"{HF}/NaiveDev/coco-2017-instance/resolve/main/data/train-00002-of-00010-792a69faefcd2420.parquet",
}
SPLITS = {  # split kita -> (file anotasi resmi, file gambar)
    "train": ("annotations/instances_train2017.json", ["coco_train0.parquet", "coco_train1.parquet", "coco_train2.parquet"]),
    "val": ("annotations/instances_val2017.json", ["coco_val.parquet"]),
}
COCO_TO_OURS = {53: 0, 52: 1, 55: 2}  # apple, banana, orange
CLASS_NAMES = ["apel", "pisang", "jeruk"]
# Di data.yaml nama kelas sengaja memakai nama COCO (bahasa Inggris). Ultralytics lalu
# mewariskan baris "kepala klasifikasi" pretrained yang namanya sama (transfer learning
# penuh). Setelah training, train.py mengganti nama kelas di model menjadi bahasa Indonesia.
TRAIN_NAMES = ["apple", "banana", "orange"]


def download(url: str, dest: Path, retries: int = 50) -> Path:
    """Unduh file dengan resume (HTTP Range) + retry - aman untuk koneksi tidak stabil."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            total = int(requests.head(url, allow_redirects=True, timeout=30).headers.get("content-length", 0))
            have = dest.stat().st_size if dest.exists() else 0
            if total and have >= total:
                return dest
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                done = have if mode == "ab" else 0
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="")
            print()
        except Exception as e:  # noqa: BLE001
            print(f"\n  gagal (percobaan {attempt}/{retries}): {e}")
            time.sleep(min(5 * attempt, 30))
    raise RuntimeError(f"Tidak bisa mengunduh {url}")


def polygons_to_yolo(segs, w, h):
    """Gabungkan poligon-poligon satu objek menjadi satu poligon & normalisasi ke 0..1."""
    from ultralytics.data.converter import merge_multi_segment

    segs = [s for s in segs if len(s) >= 6]
    if not segs:
        return []
    if len(segs) > 1:
        poly = np.concatenate(merge_multi_segment(segs), axis=0)
    else:
        poly = np.array(segs[0]).reshape(-1, 2)
    return (poly / np.array([w, h])).clip(0, 1).reshape(-1).tolist()


def build_split(split, ann_file, parquet_files, stats):
    print(f"\n== {split}: membaca {ann_file}")
    coco = json.loads((DOWNLOADS / ann_file).read_text())
    images = {im["id"]: im for im in coco["images"]}

    # Kumpulkan anotasi buah per gambar. Gambar yang punya anotasi "crowd" (sekumpulan buah
    # tanpa batas per buah) dibuang agar model tidak dihukum karena buah yang tak berlabel.
    fruit, crowd = {}, set()
    for a in coco["annotations"]:
        if a["category_id"] in COCO_TO_OURS:
            if a["iscrowd"]:
                crowd.add(a["image_id"])
            else:
                fruit.setdefault(a["image_id"], []).append(a)
    by_name = {images[i]["file_name"]: i for i in fruit if i not in crowd}
    del coco

    img_dir = DATASET / "images" / split
    lbl_dir = DATASET / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(CLASS_NAMES, 0)
    n_img = n_src = 0
    groups = []
    for f in parquet_files:
        pf = pq.ParquetFile(DOWNLOADS / f)
        n_src += pf.metadata.num_rows
        groups += [(pf, g) for g in range(pf.metadata.num_row_groups)]
    for gi, (pf, g) in enumerate(groups):
        urls = pf.read_row_group(g, columns=["coco_url"]).column("coco_url").to_pylist()
        rows = [k for k, u in enumerate(urls) if u.rsplit("/", 1)[-1] in by_name]
        if not rows:
            continue
        col = pf.read_row_group(g, columns=["image"]).column("image")
        for k in rows:
            name = urls[k].rsplit("/", 1)[-1]
            im = images[by_name[name]]
            data = col[k].as_py()["bytes"]
            img = Image.open(io.BytesIO(data))
            if img.size != (im["width"], im["height"]):
                continue  # jaga-jaga: gambar harus sama persis dengan yang dianotasi
            (img_dir / name).write_bytes(data) if img.format == "JPEG" else img.convert("RGB").save(img_dir / name)
            lines = []
            for a in fruit[by_name[name]]:
                pts = polygons_to_yolo(a["segmentation"], im["width"], im["height"])
                if len(pts) >= 6:
                    cls = COCO_TO_OURS[a["category_id"]]
                    lines.append(f"{cls} " + " ".join(f"{p:.6f}" for p in pts))
                    counts[CLASS_NAMES[cls]] += 1
            (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n")
            n_img += 1
        print(f"  row group {gi + 1}/{len(groups)}: total {n_img} gambar")
    stats["images"][split] = n_img
    stats["instances"][split] = counts
    stats["source_images_in_file"][split] = n_src


def main():
    for name, url in FILES.items():
        download(url, DOWNLOADS / name)
    with zipfile.ZipFile(DOWNLOADS / "annotations_trainval2017.zip") as z:
        for ann, _ in SPLITS.values():
            if not (DOWNLOADS / ann).exists():
                z.extract(ann, DOWNLOADS)

    stats = {"images": {}, "instances": {}, "source_images_in_file": {}}
    for split, (ann, pqf) in SPLITS.items():
        build_split(split, ann, pqf, stats)

    (DATASET / "data.yaml").write_text(
        f"path: {DATASET.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(TRAIN_NAMES))
    )
    (DATASET / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("Dataset siap di", DATASET)


if __name__ == "__main__":
    main()
