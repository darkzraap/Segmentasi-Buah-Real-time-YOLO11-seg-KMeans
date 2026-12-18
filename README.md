# Segmentasi Buah secara Real-time Menggunakan YOLO11-seg dengan Perbandingan Metode K-Means Clustering

Tugas Computer Vision: segmentasi dengan Machine Learning (K-Means) dan Deep Learning (YOLO11n-seg).
Arahkan kamera ke buah, lalu program mewarnai piksel buah dan menyebut namanya, misalnya "apel 0.91".

Kelas yang dikenali: **apel**, **pisang**, **jeruk**.

## Hasil singkat (187 gambar validasi COCO val2017)

| Model | mAP@0.5 box | mAP@0.5 mask |
|---|---|---|
| YOLO11n-seg pretrained (sebelum fine-tuning) | 0.269 | 0.254 |
| **YOLO11n-seg fine-tuned (model ini)** | **0.284** | **0.285** |

| Metode | IoU foreground |
|---|---|
| K-Means (ML klasik, k=4) | 0.210 |
| **YOLO11n-seg (deep learning)** | **0.409** |

## Instalasi
```
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell / CMD)
source .venv/Scripts/activate   # Git Bash / MSYS2
pip install -r requirements.txt
```

## Menjalankan program (model sudah dilatih: models/buah_seg.pt)
```
python realtime_segment.py                     # webcam, tekan q untuk keluar, s untuk screenshot
python realtime_segment.py --source foto.jpg   # gambar, hasil disimpan di outputs/
python kmeans_segment.py --source foto.jpg     # pembanding ML klasik (K-Means)
```

## Mengulang seluruh proses dari awal
```
python prepare_dataset.py   # 1. unduh COCO 2017 (mirror Hugging Face), saring buah, konversi ke YOLO-seg
python train.py             # 2. fine-tuning YOLO11n-seg (CPU, sekitar 1 jam)
python evaluate.py          # 3. mAP, IoU, perbandingan K-Means vs YOLO
python make_report.py --nama "Nama" --nim "NIM" --kelas "Kelas" --dosen "Dosen"   # 4. laporan PDF
```

## Struktur file

| File | Fungsi |
|---|---|
| `prepare_dataset.py` | Unduh COCO 2017, saring apel/pisang/jeruk, konversi poligon ke label YOLO-seg |
| `train.py` | Fine-tuning YOLO11n-seg (transfer learning, backbone dibekukan) |
| `evaluate.py` | Menghitung mAP, IoU, confusion matrix, perbandingan dengan K-Means |
| `kmeans_segment.py` | Segmentasi ML klasik (K-Means pada fitur warna Lab + posisi) |
| `realtime_segment.py` | Program utama: kamera / gambar / video ke deteksi + segmentasi buah |
| `make_report.py` | Membuat laporan PDF otomatis dari hasil training |
| `models/buah_seg.pt` | Model hasil training (3 kelas) |
| `models/yolo11n-seg.pt` | Bobot awal pretrained COCO (Ultralytics) |

## Dataset
Microsoft COCO 2017 (Lin dkk., 2014), kelas apple, banana, dan orange. Data train diambil dari 3 dari 10 shard train2017
(1.075 gambar, 4.132 buah) dan data validasi dari val2017 (187 gambar, 690 buah). Dataset tidak disertakan di repo;
jalankan `prepare_dataset.py` untuk mengunduhnya.
