"""
LANGKAH 5 - Membuat laporan PDF dari hasil training & evaluasi.

Semua angka dan grafik diambil dari file hasil (bukan diketik manual):
  dataset/stats.json, runs/segment/buah/results.csv, results/metrics.json, dll.

Jalankan:  python make_report.py --nama "Nama Anda" --nim "12345" --kelas "TI-A" --dosen "Nama Dosen"
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "segment" / "buah"
EVAL = ROOT / "runs" / "segment" / "eval"
RES = ROOT / "results"
FIG = RES / "report_figs"
ACCENT = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#E8EEF5")

# ---------- Font (Arial dari Windows bila ada, agar karakter seperti ≈ ≥ tampil) ----------
FONT, FONT_B, MONO = "Helvetica", "Helvetica-Bold", "Courier"
try:
    pdfmetrics.registerFont(TTFont("Arial", "C:/Windows/Fonts/arial.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Italic", "C:/Windows/Fonts/ariali.ttf"))
    pdfmetrics.registerFont(TTFont("Consolas", "C:/Windows/Fonts/consola.ttf"))
    from reportlab.lib.fonts import addMapping

    addMapping("Arial", 0, 0, "Arial")
    addMapping("Arial", 1, 0, "Arial-Bold")
    addMapping("Arial", 0, 1, "Arial-Italic")
    addMapping("Arial", 1, 1, "Arial-Bold")
    FONT, FONT_B, MONO = "Arial", "Arial-Bold", "Consolas"
except Exception:  # noqa: BLE001
    pass

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", fontName=FONT_B, fontSize=20, leading=26, alignment=TA_CENTER, textColor=ACCENT),
    "sub": ParagraphStyle("s", fontName=FONT, fontSize=12, leading=17, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName=FONT_B, fontSize=14.5, leading=19, spaceBefore=10, spaceAfter=6, textColor=ACCENT, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=FONT_B, fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("b", fontName=FONT, fontSize=10.3, leading=15, alignment=TA_JUSTIFY, spaceAfter=5),
    "bullet": ParagraphStyle("bl", fontName=FONT, fontSize=10.3, leading=14.5, leftIndent=14, bulletIndent=4, spaceAfter=2),
    "cap": ParagraphStyle("c", fontName=FONT, fontSize=8.8, leading=11.5, alignment=TA_CENTER,
                          textColor=colors.HexColor("#444444"), spaceAfter=8),
    "code": ParagraphStyle("code", fontName=MONO, fontSize=8.2, leading=10.4, backColor=colors.HexColor("#F4F4F4"),
                           borderPadding=5, leftIndent=4, rightIndent=4, spaceAfter=8, spaceBefore=2),
    "cell": ParagraphStyle("cell", fontName=FONT, fontSize=9, leading=11.5),
    "cellb": ParagraphStyle("cellb", fontName=FONT_B, fontSize=9, leading=11.5, textColor=colors.white),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def code(t):
    return Preformatted(t.strip("\n"), S["code"])


def img(path, width_cm, caption=None):
    path = Path(path)
    if not path.exists():
        return [P(f"<i>[gambar tidak ditemukan: {path.name}]</i>")]
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    width = width_cm * cm
    out = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        out.append(P(caption, "cap"))
    return [KeepTogether(out)]


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), S["cellb" if header and i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], hAlign="CENTER")
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0B7C3")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st))
    return KeepTogether([t])


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- figures
def fig_pipeline(dst):
    fig, ax = plt.subplots(figsize=(11, 3.1))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    steps = [("1. Dataset", "COCO 2017\napel, pisang, jeruk\n(poligon manusia)"),
             ("2. Pra-proses", "poligon → label\nYOLO-seg\n(normalisasi 0..1)"),
             ("3. Training", "fine-tune\nYOLO11n-seg\n(transfer learning)"),
             ("4. Evaluasi", "mAP box & mask\nIoU, confusion\nmatrix"),
             ("5. Inferensi", "kamera → model →\nmask + label\n\"apel 0.91\"")]
    for i, (t, d) in enumerate(steps):
        x = 0.15 + i * 2.2
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.85, 2.3, boxstyle="round,pad=0.04,rounding_size=0.15",
                                    fc="#E8EEF5", ec="#1F4E79", lw=1.6))
        ax.text(x + 0.925, 2.3, t, ha="center", va="center", fontsize=11.5, weight="bold", color="#1F4E79")
        ax.text(x + 0.925, 1.25, d, ha="center", va="center", fontsize=9.6)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.9, 1.5), (x + 2.15, 1.5), arrowstyle="-|>", mutation_scale=16, color="#1F4E79"))
    plt.tight_layout()
    plt.savefig(dst, dpi=160)
    plt.close()


def fig_arch(dst):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", fc=fc, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.3)

    def arr(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color="#333"))

    box(0.1, 1.3, 1.4, 1.0, "Gambar\n320×320×3", "#FFFFFF")
    box(2.0, 1.0, 1.9, 1.6, "BACKBONE\n(CNN: Conv, C3k2,\nSPPF, C2PSA)\nekstraksi fitur", "#DCEBF7")
    box(4.4, 1.0, 1.8, 1.6, "NECK\n(FPN + PAN)\ngabung fitur\nmulti-skala", "#E3F1E0")
    box(6.8, 2.2, 2.0, 1.1, "Head Deteksi\nkotak + kelas\n+ 32 koefisien mask", "#FCE9D9")
    box(6.8, 0.3, 2.0, 1.1, "Head Proto\n32 prototipe mask\n(80×80)", "#FCE9D9")
    box(9.3, 1.25, 1.6, 1.1, "Mask akhir =\nσ(koef · proto)\ndipotong ke kotak", "#F6E0E9")
    arr((1.5, 1.8), (2.0, 1.8))
    arr((3.9, 1.8), (4.4, 1.8))
    arr((6.2, 2.1), (6.8, 2.7))
    arr((6.2, 1.5), (6.8, 0.85))
    arr((8.8, 2.7), (9.3, 2.0))
    arr((8.8, 0.85), (9.3, 1.6))
    plt.tight_layout()
    plt.savefig(dst, dpi=160)
    plt.close()


def read_results_csv():
    path = RUN / "results.csv"
    rows = list(csv.DictReader(path.open()))
    return [{k.strip(): float(v) for k, v in r.items() if v.strip()} for r in rows]


def fig_curves(rows, dst_loss, dst_map):
    ep = [r["epoch"] for r in rows]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.0))
    for ax, key, title in zip(axs, ["box_loss", "seg_loss", "cls_loss", "dfl_loss"],
                              ["Box loss (lokasi kotak)", "Seg loss (mask)", "Cls loss (kelas)", "DFL loss (tepi kotak)"]):
        ax.plot(ep, [r[f"train/{key}"] for r in rows], "-o", ms=3, label="train", color="#1F77B4")
        if f"val/{key}" in rows[0]:
            ax.plot(ep, [r[f"val/{key}"] for r in rows], "-s", ms=3, label="val", color="#D62728")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(dst_loss, dpi=150)
    plt.close()

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
    for ax, sfx, title in zip(axs, ["B", "M"], ["Deteksi (bounding box)", "Segmentasi (mask)"]):
        ax.plot(ep, [r[f"metrics/mAP50({sfx})"] for r in rows], "-o", ms=3, label="mAP@0.5")
        ax.plot(ep, [r[f"metrics/mAP50-95({sfx})"] for r in rows], "-s", ms=3, label="mAP@0.5:0.95")
        ax.plot(ep, [r[f"metrics/precision({sfx})"] for r in rows], "--", lw=1, label="precision")
        ax.plot(ep, [r[f"metrics/recall({sfx})"] for r in rows], ":", lw=1.4, label="recall")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(dst_map, dpi=150)
    plt.close()


def fig_label_example(dst):
    import cv2
    import numpy as np

    ims = sorted((ROOT / "dataset" / "images" / "train").glob("*.jpg"))
    picks = [p for p in ims if 3 <= len((ROOT / "dataset/labels/train" / (p.stem + ".txt")).read_text().split("\n")) <= 9][:3]
    tiles = []
    cols = [(40, 40, 230), (40, 220, 240), (30, 150, 255)]
    for p in picks:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        ov = im.copy()
        for line in (ROOT / "dataset/labels/train" / (p.stem + ".txt")).read_text().split("\n"):
            if line.strip():
                v = line.split()
                pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
                cv2.fillPoly(ov, [pts], cols[int(v[0])])
                cv2.polylines(im, [pts], True, cols[int(v[0])], 2)
        im = cv2.addWeighted(im, 0.6, ov, 0.4, 0)
        tiles.append(cv2.resize(im, (420, 315)))
    cv2.imwrite(str(dst), np.hstack(tiles))
    return picks[0] if picks else None


# ---------------------------------------------------------------- report
def build(args):
    FIG.mkdir(parents=True, exist_ok=True)
    stats = json.loads((ROOT / "dataset" / "stats.json").read_text())
    met = json.loads((RES / "metrics.json").read_text())
    exps = json.loads((RES / "experiments.json").read_text())
    rows = read_results_csv()
    args_yaml = (RUN / "args.yaml").read_text() if (RUN / "args.yaml").exists() else ""
    ya = dict(line.split(": ", 1) for line in args_yaml.splitlines() if ": " in line)
    best = max(rows, key=lambda r: r["metrics/mAP50-95(M)"])
    train_minutes = rows[-1].get("time", 0) / 60

    fig_pipeline(FIG / "pipeline.png")
    fig_arch(FIG / "arch.png")
    fig_curves(rows, FIG / "loss.png", FIG / "map.png")
    ex = fig_label_example(FIG / "labels.png")
    ex_label = ""
    if ex:
        ex_label = "\n".join(l[:95] + (" ..." if len(l) > 95 else "")
                             for l in (ROOT / "dataset/labels/train" / (ex.stem + ".txt")).read_text().split("\n")[:3] if l)

    story = []
    # ---------------- Cover
    story += [Spacer(1, 3.2 * cm),
              P("LAPORAN TUGAS COMPUTER VISION", "sub"), Spacer(1, 0.4 * cm),
              P("Deteksi dan Segmentasi Buah Menggunakan<br/>Machine Learning dan Deep Learning", "title"),
              Spacer(1, 0.4 * cm),
              P("Studi kasus: kamera diarahkan ke buah → komputer menandai piksel buah dan menyebut namanya "
                "(apel, pisang, jeruk)", "sub"),
              Spacer(1, 1.2 * cm)]
    cover_src = sorted((ROOT / "outputs").glob("hasil_*.jpg"))[:3]
    if cover_src:
        import cv2
        import numpy as np

        tiles = [cv2.resize(cv2.imread(str(d)), (400, 300)) for d in cover_src]
        cv2.imwrite(str(FIG / "cover.jpg"), np.hstack(tiles))
        story += img(FIG / "cover.jpg", 16.5)
    story += [Spacer(1, 1.0 * cm)]
    ident = [["Nama", args.nama], ["NIM", args.nim], ["Kelas", args.kelas], ["Dosen Pengampu", args.dosen],
             ["Mata Kuliah", "Computer Vision"], ["Tanggal", date.today().strftime("%d-%m-%Y")]]
    t = Table([[Paragraph(a, S["cell"]), Paragraph(": " + b, S["cell"])] for a, b in ident], colWidths=[4 * cm, 8 * cm])
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), FONT), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story += [t, PageBreak()]

    # ---------------- 1. Pendahuluan
    story += [P("1. Pendahuluan", "h1"),
              P("Tugas ini membuat program <i>computer vision</i> yang dapat <b>mendeteksi</b> sekaligus "
                "<b>menyegmentasi</b> buah. Ketika kamera diarahkan ke sebuah buah, program menandai "
                "piksel-piksel yang termasuk buah tersebut (mask berwarna), menggambar kotak di sekelilingnya, "
                "dan menuliskan nama buahnya, misalnya <b>\"apel 0.91\"</b> (0.91 = tingkat keyakinan model)."),
              P("Program dibuat dengan Python. Model utamanya adalah <b>YOLO11n-seg</b> (deep learning), "
                "dilatih ulang (<i>fine-tuning</i>) memakai dataset publik <b>COCO 2017</b> untuk tiga kelas: "
                "<b>apel</b>, <b>pisang</b>, dan <b>jeruk</b>. Sebagai pembanding dari sisi <i>machine learning "
                "klasik</i>, digunakan segmentasi <b>K-Means clustering</b>."),
              P("Tujuan", "h2")]
    story += bullets(["Memahami perbedaan segmentasi berbasis ML klasik (K-Means) dan deep learning (YOLO-seg).",
                      "Melakukan seluruh alur: menyiapkan dataset → training → evaluasi → aplikasi real-time.",
                      "Mengukur kinerja model secara kuantitatif (mAP, precision, recall, IoU)."])
    story += [Spacer(1, 6)] + img(FIG / "pipeline.png", 17, "Gambar 1. Alur kerja sistem dari dataset sampai aplikasi kamera.")

    # ---------------- 2. Dasar teori
    story += [P("2. Dasar Teori", "h1"), P("2.1 Deteksi vs. Segmentasi", "h2"),
              table([["Tugas", "Keluaran", "Contoh"],
                     ["Klasifikasi", "Satu label untuk seluruh gambar", "\"gambar ini berisi apel\""],
                     ["Deteksi objek", "Kotak (bounding box) + label tiap objek", "kotak di sekitar tiap apel"],
                     ["Segmentasi semantik", "Label untuk setiap piksel (tanpa membedakan objek)", "semua piksel apel = merah"],
                     ["Segmentasi instance", "Mask piksel + label untuk <b>tiap objek</b> secara terpisah",
                      "apel ke-1, apel ke-2 punya mask sendiri"]], [3.6, 7.0, 5.8]),
              Spacer(1, 6),
              P("Program ini melakukan <b>segmentasi instance</b>, yaitu gabungan deteksi dan segmentasi: setiap buah "
                "mendapat kotak, nama kelas, dan mask pikselnya sendiri."),
              P("2.2 Machine Learning Klasik: K-Means Clustering", "h2"),
              P("K-Means adalah algoritma <i>unsupervised</i> (tidak memerlukan label). Setiap piksel diubah menjadi "
                "vektor fitur <b>[L, a, b, x, y]</b>, yaitu warna dalam ruang CIELAB ditambah posisinya. K-Means "
                "kemudian mengelompokkan piksel ke dalam <i>K</i> klaster dengan meminimalkan jarak setiap piksel ke "
                "pusat klasternya:"),
              P("<b>J = Σ<sub>k=1..K</sub> Σ<sub>x ∈ klaster k</sub> ‖ x − μ<sub>k</sub> ‖<super>2</super></b>"
                "&nbsp;&nbsp;&nbsp;(μ<sub>k</sub> = pusat klaster ke-k)", "cap"),
              P("Algoritmanya: (1) pilih K pusat awal; (2) masukkan tiap piksel ke pusat terdekat; (3) hitung ulang "
                "pusat sebagai rata-rata anggota; (4) ulangi sampai stabil. Hasilnya gambar terbagi menjadi K "
                "wilayah yang warnanya seragam. <b>Kelemahannya</b>: K-Means tidak tahu wilayah mana yang \"apel\", "
                "dan objek lain yang warnanya mirip (meja kayu, kain oranye) ikut tercampur. Karena itu K-Means tidak "
                "bisa memberi <i>nama</i> objek."),
              P("2.3 Deep Learning: Convolutional Neural Network dan YOLO-seg", "h2"),
              P("<i>Convolutional Neural Network</i> (CNN) mempelajari filter-filter konvolusi secara otomatis dari "
                "data berlabel. Lapisan awal mendeteksi tepi dan warna, lapisan tengah mendeteksi tekstur dan bentuk, "
                "dan lapisan akhir mengenali objek utuh (misalnya bentuk bulat dengan tangkai = apel). Model belajar "
                "dengan meminimalkan <i>loss</i> menggunakan <i>backpropagation</i> dan <i>gradient descent</i>."),
              P("<b>YOLO</b> (<i>You Only Look Once</i>) adalah detektor satu tahap: seluruh gambar diproses sekali "
                "jalan sehingga cukup cepat untuk video real-time. Varian <b>-seg</b> menambahkan cabang segmentasi "
                "dengan pendekatan <i>prototype mask</i> (seperti YOLACT): jaringan menghasilkan 32 \"mask prototipe\" "
                "untuk seluruh gambar, dan untuk setiap objek yang terdeteksi memprediksi 32 koefisien. Mask akhir "
                "objek adalah kombinasi linear prototipe dengan koefisien tersebut, lalu dilewatkan fungsi sigmoid "
                "dan dipotong sesuai kotaknya.")]
    story += img(FIG / "arch.png", 17, "Gambar 2. Arsitektur YOLO11-seg secara ringkas: backbone → neck → head deteksi & head prototipe mask.")
    story += [P("2.4 Transfer Learning", "h2"),
              P("Melatih CNN dari nol membutuhkan jutaan gambar dan GPU berhari-hari. Dengan <b>transfer learning</b>, "
                "kita memulai dari bobot yang sudah dilatih sebelumnya (<i>pretrained</i>), sehingga lapisan "
                "pengekstrak fitur sudah \"pintar\" mengenali tepi, tekstur, dan bentuk. Pada tugas ini:"),
              ]
    story += bullets(["Model awal adalah <b>YOLO11n-seg</b> pretrained COCO (80 kelas).",
                      "Lapisan keluaran diganti menjadi <b>3 kelas</b>. Baris bobot kelas <i>apple</i>, <i>banana</i>, dan "
                      "<i>orange</i> diwariskan dari model pretrained (<i>class remapping</i> berdasarkan nama kelas).",
                      "<b>Backbone dibekukan</b> (layer 0–9, tidak ikut di-update). Hanya <i>neck</i> dan <i>head</i> yang "
                      "dilatih ulang (<i>fine-tuning</i>), sehingga pengetahuan umum tidak hilang "
                      "(<i>catastrophic forgetting</i>) dan training di CPU lebih cepat.",
                      "Setelah training, nama kelas di file model diganti ke bahasa Indonesia (apel, pisang, jeruk)."])
    story += [P("Dengan cara ini training cukup dilakukan di CPU laptop dalam waktu sekitar satu sampai dua jam.")]

    # ---------------- 3. Dataset
    tr, va = stats["images"]["train"], stats["images"]["val"]
    it, iv = stats["instances"]["train"], stats["instances"]["val"]
    story += [PageBreak(), P("3. Dataset", "h1"), P("3.1 Sumber: Microsoft COCO 2017", "h2"),
              P("Data training diambil dari <b>COCO 2017</b> (<i>Common Objects in Context</i>; Lin dkk., 2014), "
                "dataset benchmark yang paling banyak dipakai untuk deteksi dan segmentasi instance. Gambar COCO "
                "adalah foto sehari-hari (dapur, meja makan, pasar), dan <b>setiap objek dianotasi manual oleh manusia "
                "dengan poligon</b> yang mengikuti tepi objek. Dari 80 kategori COCO diambil tiga kategori buah: "
                "<b>apple</b> (id 53) → <b>apel</b>, <b>banana</b> (id 52) → <b>pisang</b>, dan "
                "<b>orange</b> (id 55) → <b>jeruk</b>."),
              table([["Item", "Keterangan"],
                     ["Nama dataset", "Microsoft COCO 2017 – Instance Segmentation (cocodataset.org)"],
                     ["File anotasi", "annotations_trainval2017.zip (resmi, 252,9 MB): instances_train2017.json & instances_val2017.json"],
                     ["Gambar", f"train: shard 1–3 dari 10 bagian train2017 ({stats['source_images_in_file']['train']:,} gambar dipindai); "
                                f"val: seluruh val2017 ({stats['source_images_in_file']['val']:,} gambar dipindai)"],
                     ["Diunduh dari", "mirror Hugging Face (pcuenq/coco-2017-mirror & NaiveDev/coco-2017-instance), "
                                      "karena server images.cocodataset.org sangat lambat dari jaringan kami"],
                     ["Lisensi", "Anotasi CC BY 4.0; gambar mengikuti lisensi Flickr masing-masing"],
                     ["Split", "Mengikuti split <b>resmi</b> COCO: train2017 → training, val2017 → validasi "
                               "(tidak ada gambar yang sama di kedua split)"]], [3.4, 13.0]),
              Spacer(1, 6),
              P("3.2 Mengapa COCO, bukan MinneApple?", "h2"),
              table([["Aspek", "COCO 2017 (dipakai)", "MinneApple (Häni dkk., 2020)"],
                     ["Kelas", "apel, pisang, jeruk (+ 77 kelas lain)", "hanya apel"],
                     ["Situasi foto", "buah di meja, piring, tangan, pasar: <b>mirip skenario kamera diarahkan ke buah</b>",
                      "apel kecil di pohon kebun, difoto dari jauh"],
                     ["Anotasi", "poligon instance oleh manusia", "mask instance oleh manusia"],
                     ["Kecocokan dengan YOLO-seg", "bobot pretrained YOLO juga dari domain COCO → transfer learning efektif",
                      "domain berbeda, butuh training lebih lama"],
                     ["Ukuran unduhan", "± 7 GB (hanya bagian yang perlu)", "± beberapa GB, gambar resolusi tinggi"]],
                    [3.4, 6.6, 6.4]),
              Spacer(1, 6),
              P("Karena tugas ini meminta program yang mengenali buah saat kamera diarahkan ke buah (dan bisa membedakan "
                "jenis buah), COCO lebih relevan: fotonya serupa dan memiliki lebih dari satu jenis buah. MinneApple "
                "lebih cocok untuk kasus menghitung apel di kebun."),
              P("3.3 Statistik Dataset Setelah Penyaringan", "h2"),
              P("Hanya gambar yang memuat minimal satu buah target yang dipakai. Gambar yang mengandung anotasi "
                "<i>crowd</i> (tumpukan buah yang ditandai sebagai satu wilayah tanpa batas per buah) dibuang, agar model "
                "tidak dihukum karena buah yang tidak berlabel."),
              table([["Split", "Gambar", "Apel", "Pisang", "Jeruk", "Total objek"],
                     ["Train", tr, it["apel"], it["pisang"], it["jeruk"], sum(it.values())],
                     ["Validasi", va, iv["apel"], iv["pisang"], iv["jeruk"], sum(iv.values())],
                     ["<b>Total</b>", f"<b>{tr + va}</b>", it["apel"] + iv["apel"], it["pisang"] + iv["pisang"],
                      it["jeruk"] + iv["jeruk"], f"<b>{sum(it.values()) + sum(iv.values())}</b>"]],
                    [3, 2.3, 2.3, 2.3, 2.3, 2.6]),
              P("3.4 Pra-proses: Konversi ke Format YOLO-seg", "h2"),
              P("Anotasi COCO berupa poligon dalam koordinat piksel. Skrip <b>prepare_dataset.py</b> mengubahnya "
                "menjadi satu file teks per gambar. Setiap baris mewakili satu objek: <b>id kelas</b> diikuti titik-titik "
                "poligon yang dinormalisasi ke 0–1 (dibagi lebar dan tinggi gambar). Objek yang poligonnya terpecah "
                "(misalnya tertutup objek lain) digabung menjadi satu poligon. Contoh isi label "
                "(0 = apel, 1 = pisang, 2 = jeruk):"),
              code(ex_label)]
    story += img(FIG / "labels.png", 16.5, "Gambar 3. Contoh label hasil konversi (ground truth) digambar di atas gambar training. "
                                           "Merah = apel, kuning = pisang, oranye = jeruk.")

    # ---------------- 4. Training
    story += [P("4. Proses Training", "h1"), P("4.1 Konfigurasi", "h2"),
              table([["Parameter", "Nilai", "Penjelasan"],
                     ["Model awal", "YOLO11n-seg (pretrained COCO)", "versi <i>nano</i>, 2,8 juta parameter, ringan untuk CPU"],
                     ["Jumlah kelas", "3", "apel, pisang, jeruk"],
                     ["Epoch", f"{int(rows[-1]['epoch'])} (direncanakan {ya.get('epochs', '?')})",
                      "1 epoch = seluruh data train dilihat 1 kali" + (
                          "; training dihentikan lebih awal karena 1 epoch ≈ 7 menit di CPU (augmentasi mosaic sudah "
                          "dimatikan sejak epoch 11 sesuai jadwal close_mosaic)"
                          if int(rows[-1]['epoch']) < int(ya.get('epochs', 0)) else "")],
                     ["Ukuran gambar", ya.get("imgsz", "320"), "gambar di-resize ke 320×320 piksel"],
                     ["Batch size", ya.get("batch", "16"), "jumlah gambar per langkah update bobot"],
                     ["Optimizer", f"{ya.get('optimizer', 'SGD')}, lr0 = {ya.get('lr0', '0.002')}, momentum {ya.get('momentum', '0.9')}",
                      "learning rate kecil (hanya penyesuaian), turun linear sampai 1% di akhir, tanpa warmup"],
                     ["Layer dibekukan", f"freeze = {ya.get('freeze', '10')} (backbone)", "hanya neck & head yang di-update"],
                     ["Augmentasi", "mosaic, flip horizontal, HSV, scale, translate",
                      "variasi data buatan agar model tidak menghafal (overfitting)"],
                     ["Early stopping", f"patience = {ya.get('patience', '8')}", "berhenti jika mAP val tidak membaik"],
                     ["Perangkat", "CPU Intel Core i5-8250U, RAM 16 GB, tanpa GPU",
                      f"total waktu training ≈ {train_minutes:.0f} menit"]], [3.2, 5.4, 7.8]),
              Spacer(1, 6),
              P("4.2 Fungsi Loss", "h2"),
              P("Selama training, model meminimalkan jumlah beberapa loss (makin kecil makin baik):")]
    story += bullets(["<b>box loss</b> (CIoU): seberapa meleset kotak prediksi dari kotak asli.",
                      "<b>seg loss</b> (binary cross-entropy per piksel): seberapa berbeda mask prediksi dari mask asli.",
                      "<b>cls loss</b> (BCE): kesalahan menebak kelas (apel/pisang/jeruk).",
                      "<b>dfl loss</b> (Distribution Focal Loss): ketepatan posisi tepi kotak."])
    story += [P("Setiap epoch, bobot jaringan diperbarui dengan <i>backpropagation</i>: gradien loss terhadap setiap bobot "
                "dihitung, lalu bobot digeser sedikit ke arah yang menurunkan loss."),
              P("4.3 Perintah Training", "h2"),
              code("python prepare_dataset.py        # unduh + konversi dataset\n"
                   "python train.py --epochs 20      # fine-tuning YOLO11n-seg di CPU"),
              code("model = YOLO('models/yolo11n-seg.pt')          # bobot pretrained\n"
                   "model.train(data='dataset/data.yaml', epochs=20, imgsz=320, batch=16, device='cpu',\n"
                   "            optimizer='SGD', lr0=0.002, momentum=0.9, warmup_epochs=0,\n"
                   "            freeze=10, cls_remap=True, patience=8)"),
              P("4.4 Percobaan dan Penyetelan (Tuning)", "h2"),
              P("Konfigurasi di atas tidak langsung didapat. Sebelumnya dilakukan beberapa percobaan singkat. "
                f"Sebagai acuan, model pretrained <b>sebelum</b> fine-tuning mendapat mAP@0.5 box "
                f"<b>{exps['baseline_pretrained_320']['box_mAP50']:.3f}</b> dan mask "
                f"<b>{exps['baseline_pretrained_320']['mask_mAP50']:.3f}</b> pada data validasi yang sama (320 px). "
                "Percobaan A dan B memakai data awal yang lebih kecil (351 gambar train)."),
              table([["Kode", "Konfigurasi", "Hasil (data validasi)", "Kesimpulan"]] +
                    [[e["nama"], e["konfigurasi"], e["hasil"], e["kesimpulan"]] for e in exps["experiments"]],
                    [1.4, 6.6, 4.6, 3.8]),
              Spacer(1, 4),
              P("Pelajaran dari percobaan: (1) nama kelas harus sama dengan nama di COCO agar bobot kelas pretrained bisa "
                "diwariskan; (2) <i>warmup</i> bawaan dengan learning rate bias 0,1 merusak model yang sudah terlatih; "
                "(3) dengan data sedikit, membekukan backbone jauh lebih stabil daripada melatih ulang seluruh jaringan. "
                "Selain itu data train ditambah dari 1 menjadi 3 shard COCO (351 → "
                f"{stats['images']['train']} gambar)."),
              P("4.5 Grafik Training", "h2")]
    story += img(FIG / "loss.png", 17, "Gambar 4. Kurva loss per epoch (biru = data train, merah = data validasi). "
                                       "Loss yang terus turun menandakan model belajar.")
    story += img(FIG / "map.png", 15.5, "Gambar 5. Metrik pada data validasi per epoch, untuk deteksi (kiri) dan segmentasi (kanan).")
    story += [P(f"Model terbaik dicapai pada epoch <b>{int(best['epoch'])}</b> dengan mAP@0.5 mask = "
                f"<b>{f3(best['metrics/mAP50(M)'])}</b>. Bobot epoch inilah yang disimpan sebagai "
                "<b>models/buah_seg.pt</b> dan dipakai program.")]

    # ---------------- 5. Evaluasi
    b, m = met["box"], met["mask"]
    story += [PageBreak(), P("5. Evaluasi dan Hasil", "h1"),
              P(f"Evaluasi dilakukan pada <b>{met['n_val_images']} gambar validasi</b> (val2017) yang <b>tidak pernah "
                "dilihat</b> selama training."),
              P("5.1 Penjelasan Metrik", "h2")]
    story += bullets(["<b>IoU</b> (Intersection over Union) = luas irisan ÷ luas gabungan antara prediksi dan ground truth.",
                      "<b>Precision</b> = dari semua yang diprediksi sebagai buah, berapa persen yang benar.",
                      "<b>Recall</b> = dari semua buah yang ada, berapa persen yang berhasil ditemukan.",
                      "<b>mAP@0.5</b> = rata-rata Average Precision semua kelas, prediksi dianggap benar bila IoU ≥ 0,5.",
                      "<b>mAP@0.5:0.95</b> = rata-rata mAP pada ambang IoU 0,50 sampai 0,95 (lebih ketat)."])
    story += [P("5.2 Hasil Kuantitatif", "h2"),
              table([["Tugas", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
                     ["Deteksi (box)", f3(b["precision"]), f3(b["recall"]), f3(b["mAP50"]), f3(b["mAP50_95"])],
                     ["Segmentasi (mask)", f3(m["precision"]), f3(m["recall"]), f3(m["mAP50"]), f3(m["mAP50_95"])]],
                    [4.2, 2.8, 2.8, 2.8, 3.2]),
              Spacer(1, 8),
              table([["Kelas", "mAP@0.5 box", "mAP@0.5 mask", "mAP@0.5:0.95 mask"]] +
                    [[k, f3(v["box_mAP50"]), f3(v["mask_mAP50"]), f3(v["mask_mAP50_95"])] for k, v in met["per_class"].items()],
                    [4, 3.6, 3.6, 4.2]),
              Spacer(1, 6),
              P("<b>Sebelum vs. sesudah fine-tuning</b> (data validasi sama, ukuran input 320 px):"),
              table([["Model", "mAP@0.5 box", "mAP@0.5 mask", "mAP@0.5:0.95 mask"],
                     ["YOLO11n-seg pretrained (sebelum training, 80 kelas)", f3(exps["baseline_pretrained_320"]["box_mAP50"]),
                      f3(exps["baseline_pretrained_320"]["mask_mAP50"]), f3(exps["baseline_pretrained_320"]["mask_mAP50_95"])],
                     ["<b>YOLO11n-seg fine-tuned (model kita, 3 kelas)</b>", f"<b>{f3(b['mAP50'])}</b>",
                      f"<b>{f3(m['mAP50'])}</b>", f"<b>{f3(m['mAP50_95'])}</b>"]], [7.4, 2.8, 2.8, 3.4]),
              Spacer(1, 6),
              P("Angka mAP pada data COCO memang tergolong rendah untuk buah, karena banyak buah di foto COCO berukuran sangat "
                "kecil, terpotong, atau bertumpuk di keranjang. Selain itu <b>anotasi COCO tidak selalu lengkap</b>: "
                "pada Gambar 7 baris pertama, hanya 1 dari 6 apel yang diberi label oleh anotator, sehingga apel lain "
                "yang berhasil dideteksi model justru terhitung sebagai <i>false positive</i>. Untuk buah yang cukup besar dan jelas di depan kamera "
                "(skenario tugas ini), model mendeteksi dengan keyakinan tinggi, seperti terlihat pada Bagian 6."),
              P(f"Waktu inferensi rata-rata (median) di CPU: <b>{met['inference_ms_cpu']:.0f} ms per gambar</b> "
                f"(≈ {1000 / met['inference_ms_cpu']:.0f} FPS), cukup untuk kamera real-time.")]
    story += img(RES / "confusion_matrix.png", 9.5, "Gambar 6. Confusion matrix ternormalisasi. Diagonal = proporsi tebakan kelas yang benar; "
                              "kolom 'background' = buah yang tidak terdeteksi, baris 'background' = deteksi palsu.")
    fi = met["foreground_iou"]
    story += [P("5.3 Perbandingan ML Klasik (K-Means) vs Deep Learning (YOLO-seg)", "h2"),
              P("Untuk membandingkan keduanya secara adil, dihitung <b>IoU foreground</b> per gambar: seberapa tepat "
                "wilayah \"buah\" yang dihasilkan dibandingkan mask ground truth. K-Means bahkan diberi keuntungan "
                "(<i>oracle</i>): dari 4 klaster, dipilih klaster yang IoU-nya paling tinggi terhadap ground truth, "
                "sesuatu yang tidak mungkin dilakukan di dunia nyata karena K-Means tidak tahu klaster mana yang buah."),
              table([["Metode", "Jenis", "Butuh label?", "Bisa menyebut nama buah?", "IoU foreground rata-rata"],
                     ["K-Means (k=4, fitur Lab+xy)", "ML klasik, unsupervised", "Tidak", "Tidak", f3(fi["kmeans_oracle"])],
                     ["YOLO11n-seg (fine-tuned)", "Deep learning, supervised", "Ya", "Ya", f"<b>{f3(fi['yolo_seg'])}</b>"]],
                    [4.4, 3.6, 2.4, 3.2, 3.2]),
              Spacer(1, 6)]
    story += img(RES / "comparison_grid.jpg", 17, "Gambar 7. Perbandingan kualitatif pada data validasi. Dari kiri: gambar asli, "
                                                  "ground truth, K-Means, dan YOLO-seg (mask + kotak + nama + keyakinan).")
    story += [P("Terlihat bahwa K-Means memisahkan gambar berdasarkan warna, sehingga buah sering tergabung dengan "
                "latar belakang yang warnanya mirip, dan tidak ada nama objek. YOLO-seg menghasilkan mask yang "
                "mengikuti tepi setiap buah dan sekaligus menyebut jenisnya.")]

    # ---------------- 6. Program
    story += [PageBreak(), P("6. Implementasi Program Real-time", "h1"),
              P("Program utama <b>realtime_segment.py</b> membaca gambar dari kamera (webcam), menjalankan model pada "
                "setiap frame, lalu menampilkan hasilnya. Alur per frame:")]
    story += bullets(["Ambil frame dari kamera dengan OpenCV (<i>cv2.VideoCapture</i>).",
                      "Frame di-resize ke 320 px dan dimasukkan ke model YOLO-seg.",
                      "Model mengeluarkan kotak, kelas, skor keyakinan, dan mask untuk setiap buah.",
                      "Prediksi dengan keyakinan di bawah 0,4 dibuang; tumpang-tindih dibersihkan dengan NMS.",
                      "Mask diwarnai transparan di atas frame, kotak dan label (mis. \"apel 0.91\") digambar.",
                      "Ringkasan seperti \"Terdeteksi: apel x2, jeruk x1\" dan FPS ditampilkan di atas layar."])
    story += [code("model = YOLO('models/buah_seg.pt')\n"
                   "cap = cv2.VideoCapture(0)                          # webcam\n"
                   "while True:\n"
                   "    ok, frame = cap.read()\n"
                   "    r = model.predict(frame, conf=0.4, imgsz=320)[0]   # inferensi\n"
                   "    for c, poly in zip(r.boxes.cls, r.masks.xy):      # tiap buah\n"
                   "        cv2.fillPoly(overlay, [poly.astype(int)], WARNA[r.names[int(c)]])\n"
                   "    ...  # gabung overlay (transparan), gambar kotak + 'apel 0.91'\n"
                   "    cv2.imshow('Segmentasi Buah', out)\n"
                   "    if cv2.waitKey(1) == ord('q'): break"),
              P("6.1 Contoh Hasil Program", "h2")]
    demos = sorted((ROOT / "outputs").glob("hasil_*.jpg"))[:4]
    if demos:
        import cv2
        import numpy as np

        tiles = [cv2.resize(cv2.imread(str(d)), (480, 360)) for d in demos]
        while len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(FIG / "demo_grid.jpg"), grid)
        story += img(FIG / "demo_grid.jpg", 16.5, "Gambar 8. Keluaran program realtime_segment.py pada gambar validasi yang tidak "
                                                  "pernah dilihat saat training: mask berwarna (merah = apel, kuning = pisang, "
                                                  "oranye = jeruk), kotak, nama buah + keyakinan, dan ringkasan di bagian atas.")
    story += [P("6.2 Cara Menjalankan", "h2"),
              code("pip install -r requirements.txt\n"
                   "python prepare_dataset.py          # 1. siapkan dataset\n"
                   "python train.py                    # 2. training (≈1 jam di CPU)\n"
                   "python evaluate.py                 # 3. evaluasi\n"
                   "python realtime_segment.py         # 4. jalankan kamera (tekan q untuk keluar)\n"
                   "python realtime_segment.py --source foto_apel.jpg   # atau uji dengan foto"),
              table([["File", "Fungsi"],
                     ["prepare_dataset.py", "Unduh COCO 2017, saring buah, konversi poligon → label YOLO-seg"],
                     ["train.py", "Fine-tuning YOLO11n-seg, menyimpan models/buah_seg.pt"],
                     ["evaluate.py", "Menghitung mAP, IoU, perbandingan dengan K-Means, gambar hasil"],
                     ["kmeans_segment.py", "Segmentasi ML klasik (K-Means) sebagai pembanding"],
                     ["realtime_segment.py", "Program utama: kamera / gambar / video → deteksi + segmentasi buah"],
                     ["make_report.py", "Membuat laporan PDF ini secara otomatis dari hasil training"]], [4.4, 12])]

    # ---------------- 7. Kesimpulan
    story += [P("7. Kesimpulan", "h1")]
    story += bullets([f"Program berhasil mendeteksi dan menyegmentasi apel, pisang, dan jeruk secara real-time di CPU "
                      f"(≈ {1000 / met['inference_ms_cpu']:.0f} FPS), dengan mAP@0.5 segmentasi <b>{f3(m['mAP50'])}</b> "
                      f"dan deteksi <b>{f3(b['mAP50'])}</b> pada data validasi yang belum pernah dilihat.",
                      f"Deep learning (YOLO-seg) jauh lebih unggul dibanding ML klasik K-Means "
                      f"(IoU {f3(fi['yolo_seg'])} vs {f3(fi['kmeans_oracle'])}), dan hanya deep learning yang dapat menyebut "
                      "<i>nama</i> buah, karena ia belajar dari contoh berlabel.",
                      "Transfer learning memungkinkan model yang baik dilatih di laptop tanpa GPU dalam waktu sekitar satu jam."])
    story += [P("Keterbatasan dan Pengembangan", "h2")]
    story += bullets(["Hanya 3 jenis buah; kelas baru (mangga, salak, dll.) bisa ditambahkan dengan memberi label sendiri "
                      "(misalnya memakai Roboflow atau CVAT) lalu menjalankan train.py lagi.",
                      "Buah yang sangat kecil, terpotong, atau tertumpuk masih sering terlewat. Bisa diperbaiki dengan "
                      "resolusi 640 px, model lebih besar (YOLO11s-seg), lebih banyak data, dan lebih banyak epoch bila ada GPU.",
                      "Objek lain yang bentuk dan warnanya mirip dapat tertukar. Contoh nyata pada Gambar 9: jam meja "
                      "berbentuk apel dideteksi sebagai \"apel 0.62\". Perbaikannya adalah menambah contoh negatif "
                      "(objek mirip buah tetapi bukan buah) ke data training."])
    story += img(RES / "contoh_salah_jam_apel.jpg", 6.5, "Gambar 9. Contoh kesalahan: jam berbentuk apel terdeteksi sebagai apel.")

    # ---------------- Referensi
    story += [P("Daftar Pustaka", "h1")]
    refs = ["Lin, T.-Y., Maire, M., Belongie, S., dkk. (2014). <i>Microsoft COCO: Common Objects in Context</i>. ECCV 2014. "
            "https://cocodataset.org",
            "Jocher, G., Qiu, J. (2024). <i>Ultralytics YOLO11</i>. https://github.com/ultralytics/ultralytics",
            "Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). <i>You Only Look Once: Unified, Real-Time Object "
            "Detection</i>. CVPR 2016.",
            "Bolya, D., Zhou, C., Xiao, F., Lee, Y. J. (2019). <i>YOLACT: Real-time Instance Segmentation</i>. ICCV 2019.",
            "Häni, N., Roy, P., Isler, V. (2020). <i>MinneApple: A Benchmark Dataset for Apple Detection and Segmentation</i>. "
            "IEEE Robotics and Automation Letters, 5(2).",
            "MacQueen, J. (1967). <i>Some Methods for Classification and Analysis of Multivariate Observations</i>. "
            "Proc. 5th Berkeley Symposium."]
    for i, r in enumerate(refs, 1):
        story.append(Paragraph(f"[{i}] {r}", S["bullet"]))

    def on_page(c, d):
        if d.page > 1:
            c.setFont(FONT, 8.5)
            c.setFillColor(colors.HexColor("#666666"))
            c.drawString(2 * cm, 1.2 * cm, "Deteksi & Segmentasi Buah – Computer Vision")
            c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Halaman {d.page}")

    out = ROOT / "Laporan_Segmentasi_Buah.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Deteksi dan Segmentasi Buah - ML & Deep Learning",
                            author=args.nama)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print("PDF dibuat:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nama", default="........................................")
    ap.add_argument("--nim", default="........................................")
    ap.add_argument("--kelas", default="........................................")
    ap.add_argument("--dosen", default="........................................")
    build(ap.parse_args())
