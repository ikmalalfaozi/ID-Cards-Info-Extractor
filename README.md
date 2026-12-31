# ID Cards Info Extractor

Ekstraksi informasi dari foto KTP, SIM, dan Paspor Indonesia menjadi JSON. Foto mentah (miring, buram, ada latar) melewati
deteksi dokumen, perataan perspektif, koreksi rotasi, perbaikan kualitas citra, lalu dibaca oleh model OCR
tanpa-detektor-teks (Donut).

Dikembangkan sebagai bagian dari Tugas Akhir di ITB, "Pengembangan Sistem untuk Ekstraksi Informasi dari ID Card".

## Alur

```
foto mentah
  -> DocDetector (YOLO segmentasi)         temukan dokumen dan mask-nya
  -> CornerDetector (DocAligner, ONNX)     empat sudut dokumen
  -> warp_image                            dokumen tampak lurus dari depan
  -> DocOrientationDetector (YOLO)         putar ke posisi tegak (0/90/180/270)
  -> classify_document_type (YOLO)         KTP / SIM / Passport / Other
  -> preprocessing                         CLAHE, denoise, deblur (atau NAFNet)
  -> DonutInfoExtractor                    JSON: nama, nomor identitas, dst.
```

Setiap tahap berdiri sendiri dan bisa dipakai tanpa tahap lain. Contoh per tahap ada di
[`examples/pipeline_stages.py`](examples/pipeline_stages.py).

## Pasang

Python 3.10-3.13. Dari root repo:

```bash
pip install -e ".[onnx-cpu]"        # atau ".[onnx-gpu]"
python -m idcard_extractor.smoke    # memeriksa impor, device, model, dan detektor
```

Model (alur dasar sekitar 1 GB, sebagian besar Donut) diunduh otomatis dari Hugging Face pada pemakaian pertama dan diverifikasi sha256-nya.
torch/torchvision tidak dipasang oleh perintah di atas; di Colab dan Kaggle sudah tersedia, di tempat lain pasang
dulu (lihat [`docs/INSTALL.md`](docs/INSTALL.md), termasuk Windows, Colab, Kaggle, dan variabel lingkungan).

## Pakai

Gambar di `demo_input/` sintetis (data fiktif, dibuat oleh `scripts/make_demo_images.py`), jadi tidak ada data pribadi.
Pengklasifikasi jenis dokumen menilainya "Other" karena bukan dokumen asli, sehingga contoh baris perintah memakai
`--skip-filter`; untuk foto KTP/SIM/Paspor sungguhan flag itu tidak perlu. Hasil OCR pada gambar sintetis hanya indikatif.

```bash
python examples/pipeline_stages.py demo_input/contoh_ktp.jpg --skip-filter
python examples/pipeline_stages.py demo_input/contoh_ktp.jpg --skip-filter --until preprocess   # tanpa Donut
```

Dari Python:

```python
import cv2
from PIL import Image
from idcard_extractor.image_alignment import DocDetector, CornerDetector, DocOrientationDetector, warp_image
from idcard_extractor.ocr import DonutInfoExtractor

rgb = cv2.cvtColor(cv2.imread("demo_input/contoh_ktp.jpg"), cv2.COLOR_BGR2RGB)

doc = max(DocDetector().detect_and_segment(rgb, conf=0.5), key=lambda d: int(d["mask"].sum()))
corners = CornerDetector().detect_corners(rgb, mask=doc["mask"])
card = warp_image(rgb, corners)

orientation = DocOrientationDetector()
card = orientation.correct_orientation(card, orientation.detect_orientation(card))

print(DonutInfoExtractor().predict(Image.fromarray(card)))   # dict berisi field dokumen
```

Gambar antar tahap berupa `np.ndarray` RGB (HWC, uint8). Field hasilnya bergantung jenis dokumen: KTP (mis. `nomor_identitas`, `nama_lengkap`,
`tempat_tanggal_lahir`), SIM (`nomor_sim`, `golongan_sim`), Paspor (`nomor_paspor`, `jenis_paspor`). Contoh di atas melewati tahap preprocessing; tahap itu ada di contoh per tahap.
`CornerDetector(select_by="mask_iou")` (bawaan `"area"`, setelan tesis) memilih antara sudut DocAligner dan poligon kontur berdasarkan kecocokan dengan mask, bukan luas terbesar; pada validasi bersih IoU >= 0,90 naik dari 95,5% ke 97,3%.

Device dipilih otomatis (CUDA bila ada); paksa CPU dengan `IDCARD_DEVICE=cpu`. Donut punya opsi kecepatan
(`num_beams`, `max_length`, `dtype`, `quantize`, `predict_batch`, `stop_on_repeat`) dan satu opsi akurasi (`unk_to_one`), semuanya mati secara bawaan agar sama dengan
setelan tesis. Pengaruhnya pada akurasi perlu divalidasi sebelum dipakai; lihat bagian "Kecepatan Donut" di `docs/INSTALL.md`.

## Isi repo

| Lokasi | Isi |
|---|---|
| `idcard_extractor/image_alignment/` | detektor dokumen, sudut (DocAligner lewat onnxruntime), orientasi, warp |
| `idcard_extractor/preprocessing/` | contrast enhancement, denoising, deblurring klasik (`msr`, `msrcr`, `msrcp` punya opsi `fast=True`, lihat catatan di bawah) |
| `idcard_extractor/nafnet/` | NAFNet untuk restorasi (konfigurasi di `nafnet/options/`; `model.optimize(...)` opsional untuk mempercepat, lihat catatan di bawah) |
| `idcard_extractor/ocr/` | `DonutInfoExtractor` |
| `idcard_extractor/model_store.py`, `model_manifest.json` | unduhan model, dipin ke commit dan sha256 |
| `examples/`, `notebooks/` | contoh per tahap; notebook smoke test Colab/Kaggle |
| `scripts/` | `install.sh`, `upload_models.py` (merilis model baru) |
| `docs/` | instalasi, rancangan penyimpanan model, rancangan portabilitas |
| `tests/` | tes `pytest` (tanpa jaringan dan tanpa file model sungguhan) |

```bash
pip install -e ".[dev]" && pytest
```

Catatan `fast=True` pada `msr`, `msrcr`, `msrcp`: blur Gauss bersigma besar dikerjakan pada resolusi diperkecil dengan float32, sehingga 7 sampai 36 kali lebih cepat
(citra 856x540, CPU 4 inti) dan PSNR 42 sampai 53 dB terhadap jalur asli. Bawaannya tetap `fast=False`. Kesetaraan CER Donut baru teruji pada
kondisi asli dan bayangan (MSRCR, MSRCP); pada citra gelap belum terbukti setara, jadi pakai untuk kecepatan, bukan sebagai klaim hasil identik.

Catatan `optimize` pada NAFNet: `create_model(opt, optimize={"precision": "fp16", "compile": True})` atau `model.optimize(precision=..., compile=..., channels_last=True,
fast_layernorm=True)` mempercepat inferensi; bawaannya tidak berubah (tanpa `optimize` jalur lama dipakai apa adanya). `fp16`, `autocast` dan `compile` hanya untuk CUDA
(di CPU memunculkan `ValueError`). Hasil uji di GPU T4, citra 856x540, 100 dokumen, margin kesetaraan CER Donut +-0,005:

| Model | Opsi | Kecepatan | Kesetaraan CER |
|---|---|---|---|
| NAFNet-SIDD-W32 (denoising) | `fp16` + `compile` | 4,2x | setara |
| NAFNet-REDS-W64 (deblurring) | `fp32` + `compile` | 1,4x | setara |
| NAFNet-REDS-W64 | `autocast` + `compile` | 4,5x | setara pada blur gerak; **belum terbukti** pada blur rata-rata 7x7 (selisih CER -0,0066 sampai 0,0085) |
| NAFNet-REDS-W64 | `fp16` | n/a | keluaran NaN, jangan dipakai |

Kombinasi lain (SIDD-W64, GoPro, GPU selain T4) belum diuji. `compile` memakan 37 sampai 55 detik pada panggilan pertama dan dikompilasi untuk satu bentuk masukan
(856x540); bentuk baru memicu kompilasi ulang. Jalur CUDA belum diuji oleh tes otomatis di repo ini (tes CUDA di `tests/test_nafnet_optimize.py` dilewati tanpa GPU).

## Status pengujian

Diuji: Linux/WSL (Python 3.11 dan 3.13, CPU) dan Kaggle (Tesla T4, Python 3.13). Belum diuji: Windows, Colab,
`onnxruntime-gpu`, dan kesetaraan penuh dengan hasil tesis pada seluruh dataset (2.573 gambar). Rinciannya ada di
`docs/INSTALL.md`.

## Lisensi

Kode proyek ini dilisensikan di bawah **GNU AGPL-3.0** (lihat [`LICENSE`](LICENSE)), Copyright (C) 2025-2026 Ikmal Alfaozi. Alasannya:
`ultralytics` berlisensi AGPL-3.0 dan di-import langsung oleh detektor dokumen. Menjalankan versi yang sudah diubah sebagai layanan
jaringan mewajibkan penyediaan kode sumbernya kepada penggunanya.

Kode, model, dan pustaka pihak ketiga serta lisensinya didaftar di [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); teks lisensi yang
wajib dipertahankan ada di [`LICENSES/`](LICENSES). Ringkasnya:

- **Model** ada di Hugging Face: [`ikmalalfaozi/id-cards-extractor-models`](https://huggingface.co/ikmalalfaozi/id-cards-extractor-models)
  (YOLO, NAFNet, DocAligner) dan `ikmalalfaozi/donut-base-finetuned-ktp-sim-passport-v3` (Donut).
- **DocAligner:** kode asli berlisensi Apache-2.0 ([DocsaidLab/DocAligner](https://github.com/DocsaidLab/DocAligner)). Bobotnya
  diterbitkan ulang dengan atribusi, tetapi penulis aslinya belum menyatakan lisensi untuk bobot maupun data latihnya.
- **NAFNet dan Donut** berlisensi MIT; bobot NAFNet tidak dinyatakan lisensinya secara terpisah.
- Dataset tesis tidak disertakan.
