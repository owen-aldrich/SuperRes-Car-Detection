# CarDetection–VSR

Analisis pengaruh fine-tuning YOLOv8s dan RealBasicVSR pretrained terhadap deteksi **car** pada video CCTV. Proyek berada langsung di root workspace ini. **Seluruh implementasi dan pengujian berupa Jupyter Notebook**, sesuai arahan terbaru; tidak menggunakan modul `.py`.

Kode tersedia untuk tahap 01, 05, 06, dan 07. Tahap 02–04 berupa placeholder karena dataset belum tersedia. Belum ada training, inference pretrained, hasil penelitian, perbandingan akhir, atau deployment.

## Rancangan dan urutan kerja

| Eksperimen | Input | Detektor | Tujuan |
|---|---|---|---|
| M0 | Frame CCTV original | YOLOv8s COCO, car ID 2 → 0 | Baseline |
| M1 | Frame CCTV original | YOLOv8s hasil satu fine-tuning | Pengaruh adaptasi CCTV |
| M2 | PNG SR x4 RealBasicVSR | best.pt identik dengan M1 | Pengaruh SR |

Semua eksperimen memakai frame test, ground truth, threshold, ukuran input model, dan evaluator yang sama. Resolusi sumber dipertahankan. Resize/letterbox internal YOLO diperbolehkan. Bounding box hasil deteksi SR dikembalikan ke koordinat original sebelum metrik dihitung. Test tidak dipakai untuk training, tuning, early stopping, atau memilih checkpoint.

Rencana implementasi yang digunakan: periksa workspace → tetapkan kontrak/config → buat environment dan placeholder → implementasikan M0, M1, SR/M2 → simpan metrik/artefak → uji sintetis → lengkapi dokumentasi. Mengikuti perubahan arahan, fungsi bersama dipindahkan ke sel notebook; tidak ada parser dataset mentah.

## Struktur

```text
configs/
  dataset.yaml, training.yaml, detection.yaml, realbasicvsr.yaml
notebooks/
  01_environment_setup.ipynb
  02_data_understanding.ipynb       # deferred
  03_data_validation.ipynb          # deferred
  04_data_preprocessing.ipynb       # deferred
  05_M0_baseline.ipynb
  06_M1_finetuning.ipynb
  07_M2_realbasicvsr.ipynb
tests/
  test_pipeline.ipynb
data/
  raw/
  processed/
    images/{train,val,test}/
    labels/{train,val,test}/
    sequences/test/                # dapat berupa referensi, bukan salinan frame
    manifest.csv                   # dibuat setelah format sumber dikonfirmasi
    data.yaml                      # dibuat setelah preprocessing nyata
  super_resolution/realbasicvsr/
models/
  pretrained/
  M1/
  realbasicvsr/
outputs/{M0,M1,M2}/
requirements.txt
requirements-realbasicvsr.txt
```

`external/RealBasicVSR` dibuat oleh anggota kelompok saat clone implementasi resmi. Dataset, weights, environment, source eksternal dan output besar diabaikan Git. File `.gitkeep` mempertahankan folder kosong. Repository GitHub: [owen-aldrich/SuperRes-Car-Detection](https://github.com/owen-aldrich/SuperRes-Car-Detection).

## Instalasi dua environment

Gunakan Python **3.10**, NVIDIA GPU dan driver yang mendukung runtime CUDA pilihan. Periksa GPU/driver dengan `nvidia-smi`. Toolkit CUDA lokal tidak selalu diperlukan untuk wheel PyTorch; driver tetap diperlukan. Versi CUDA yang ditampilkan `nvidia-smi` dapat berbeda dari `torch.version.cuda`.

| Komponen | Car YOLO | Car RealBasicVSR |
|---|---|---|
| Python | 3.10 | 3.10 |
| PyTorch / torchvision | 2.5.1 / 0.20.1 | 1.13.1 / 0.14.1 |
| Runtime CUDA contoh | 12.1 | 11.7 |
| Library utama | Ultralytics 8.3.40 | mmcv-full 1.7.1, mmedit 0.16.0 |
| NumPy | 1.26.4 | 1.23.5 |

Ini resep versi yang dipatok berdasarkan dokumentasi dan batas dependensi; instalasi lengkap dan operasi CUDA belum diuji di komputer penulis. Pasangan torch/torchvision mengikuti [arsip instalasi PyTorch](https://pytorch.org/get-started/previous-versions/). Batas MMCV MMEditing 0.16.0 mencakup versi pilihan ([sumber resmi](https://github.com/open-mmlab/mmediting/blob/v0.16.0/mmedit/__init__.py)). Wheel CPython 3.10 Linux/Windows tersedia pada [indeks MMCV CUDA 11.7/torch 1.13](https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html). Ini belum menjamin dukungan GPU yang sangat baru oleh stack legacy.

**Car YOLO — Windows PowerShell**, dari root project:

```powershell
py -3.10 -m venv .venv-yolo
.\.venv-yolo\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name car-yolo --display-name "Car YOLO"
jupyter lab
```

**Car RealBasicVSR — PowerShell**, terminal baru dari root:

```powershell
py -3.10 -m venv .venv-sr
.\.venv-sr\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "setuptools==69.5.1" "wheel" "numpy==1.23.5"
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install --only-binary=:all: mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
python -m pip install -r requirements-realbasicvsr.txt
python -m pip check
python -m ipykernel install --user --name car-realbasicvsr --display-name "Car RealBasicVSR"
git clone https://github.com/ckkelvinchan/RealBasicVSR.git external/RealBasicVSR
git -C external/RealBasicVSR rev-parse HEAD
```

MMCV 2.x dan MMagic modern menggunakan API berbeda; jangan mengganti paket legacy secara langsung. `torchvision 0.14.1` juga mempertahankan API yang dibutuhkan facexlib legacy. Dua environment harus tetap terpisah. Server Jupyter dari environment YOLO dapat memilih kedua kernel yang telah didaftarkan.

**Linux**: gunakan `python3.10 -m venv .venv-yolo` / `.venv-sr` dan `source .venv-yolo/bin/activate` / `source .venv-sr/bin/activate`, lalu perintah `python -m pip ...` yang sama. Linux/WSL2 dapat dipertimbangkan bila compiled ops Windows bermasalah. Simpan source/dataset/path konfigurasi yang sama.

Periksa notebook 01 pada masing-masing kernel. `check_gpu()` menampilkan Python, PyTorch, CUDA availability/version, nama GPU, total/free VRAM dalam byte. Training dan inference penelitian menolak fallback CPU otomatis. Mode CPU `allow_cpu=True` hanya tersedia untuk smoke yang sengaja dibuat dan ditandai `research_result:false`; tidak tersedia tombol CLI yang memicu pekerjaan berat.

Untuk unit tests lokal minimal, paket yang diperlukan adalah NumPy, PyYAML, OpenCV, torch, pycocotools dan nbformat; tidak perlu weights atau GPU. Instalasi penuh tidak dilakukan otomatis dari notebook. Setiap run merekam daftar paket aktual dalam `environment.txt`; dua requirements merupakan pin dependensi utama, bukan lock seluruh paket transitif.

## Menyiapkan weights

Anggota kelompok menyiapkan manual:

- `models/pretrained/yolov8s.pt`: pretrained COCO YOLOv8s resmi, sama untuk M0 dan inisialisasi M1. Ambil dari [rilis Ultralytics assets](https://github.com/ultralytics/assets/releases); pilih aset **yolov8s.pt**.
- `models/realbasicvsr/RealBasicVSR_x4.pth`: checkpoint melalui tautan pretrained di [README resmi RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR#inference). Nama unduhan dapat berbeda; sesuaikan `checkpoint` di YAML atau nama lokalnya. Tidak ada URL checkpoint hasil tebakan dalam kode.
- Config model SR berasal dari clone: `configs/realbasicvsr_x4.py` relatif terhadap repository eksternal. Bekukan commit yang dipakai untuk seluruh run; wrapper merekam Git HEAD dan menolak tracked source yang diubah.

Semua loader memerlukan file lokal; tidak ada downloader dataset/weights. Wrapper SR membangun backbone melalui builder resmi, mengekstrak `generator_ema.*` dari state_dict dan memakai strict loading. Ini mengikuti pemilihan EMA saat inference MMEditing ([forward_test resmi](https://github.com/open-mmlab/mmediting/blob/v0.16.0/mmedit/models/restorers/real_esrgan.py)); discriminator/loss tidak dibuat agar tidak mengunduh VGG yang tidak dibutuhkan. Format checkpoint lain ditolak dengan pesan jelas.

Referensi repository RealBasicVSR berlisensi [Apache 2.0](https://github.com/ckkelvinchan/RealBasicVSR/blob/master/LICENSE). Ultralytics versi yang dipakai mendeklarasikan [AGPL 3.0](https://github.com/ultralytics/ultralytics/blob/v8.3.40/pyproject.toml). Periksa ketentuan distribusi checkpoint dan dataset dari sumber masing-masing.

## Kontrak preprocessing yang masih menunggu dataset

Tidak ada parser dataset spesifik, proses split, ekstraksi video, atau konversi anotasi yang dijalankan saat ini. Struktur di atas merupakan **target output**, bukan asumsi struktur dataset original.

`manifest.csv` wajib mempunyai:

| Kolom | Ketentuan |
|---|---|
| image_id | Unik secara global; string |
| image_path | Path relatif terhadap root project, frame original |
| label_path | Path label YOLO; wajib pada complete/verified_empty |
| video_id, sequence_id | Identitas asli; wajib |
| camera_id | Opsional; wajib bila unit split kamera |
| frame_index | Integer indeks original; unik dan kontinu dalam sequence test |
| split | train / val / test |
| width, height | Dimensi original positif |
| annotation_status | Status cakupan anotasi yang sudah diperiksa |
| fps | Opsional; FPS asli positif, wajib bila mengekspor video |

Path tidak boleh absolut atau keluar root project. Sequence dikenali melalui `(camera_id, video_id, sequence_id)`; urutan berdasarkan frame_index numerik, bukan sort nama file. FPS/dimensi harus konsisten di satu sequence. Context temporal test tidak boleh hilang. Bila data asli memiliki gap atau variabel frame rate, laporkan dan sepakati representasinya terlebih dahulu; jangan mengisi FPS atau frame secara fiktif.

Status anotasi:

- `complete`: seluruh car yang masuk kebijakan anotasi telah diperiksa, minimal satu car bbox.
- `verified_empty`: sudah diperiksa tidak ada car yang wajib dilabel, dan file label benar-benar kosong.
- `unannotated`: frame konteks tanpa anotasi untuk evaluasi.
- `partial`, `ignore`, `unknown`: cakupan belum dapat diperlakukan sebagai GT lengkap.

Seluruh frame test diprediksi dan masuk SR. Metrik hanya dihitung pada `complete` dan `verified_empty`; frame lainnya dicatat sebagai pengecualian di metrics.json dan ground_truth.json. Kehadiran partial/ignore dilaporkan; kode saat ini **tidak menafsirkan geometri ignore region**. Jangan menandai frame tersebut complete. Kebijakan evaluasi region harus diputuskan setelah format dataset diketahui. Train/val menolak seluruh status selain complete/verified_empty agar objek tak beranotasi tidak menjadi background otomatis.

Format label processed:

```text
class_id x_center y_center width height
```

Class ID selalu 0; koordinat dinormalisasi terhadap gambar original dan bbox harus berada dalam batas frame. Layout train/val menggunakan `images/<split>/<relative-stem>.<ext>` dengan `labels/<split>/<relative-stem>.txt`. Test bisa mereferensikan satu salinan frame yang juga berfungsi sebagai sequence; tidak perlu menyalin semua frame ke sequences/test.

Setelah preprocessing nyata selesai, `data/processed/data.yaml` minimal mendeklarasikan:

```yaml
path: data/processed
train: images/train
val: images/val
test: images/test
names: {0: car}
nc: 1
```

Adapter training menghasilkan YAML runtime dari daftar manifest yang disetujui dan hanya memuat train/val. `path` contoh di atas merupakan relatif terhadap root proyek dalam kontrak ini; gunakan adapter notebook saat training agar resolver path Ultralytics tidak bergantung pada folder datasets global. Tidak ada download directive. YAML runtime mengandung absolute paths komputer pelaksana; konfigurasi sumber tetap relatif dan harus diregenerasi bila pindah komputer.

Split awal 70/15/15 dapat disesuaikan setelah official split dan grouping diketahui. Default guard memakai video_id; pilih sequence_id atau camera_id di configs/dataset.yaml jika metodologi mengharuskannya. Keanggotaan sequence tetap tidak boleh melintasi split. Guard identifier belum mendeteksi duplikat konten antarvideo atau overlap dari ekspor ulang; audit tersebut tetap tugas tahap 03.

Set `ready:true` hanya setelah tahap 02–04 selesai. Kekurangan file akan menghasilkan informative error sebelum model dijalankan.

## Menjalankan notebook

1. Buka root project dengan VS Code atau Jupyter. Pilih kernel **Car YOLO**.
2. Jalankan notebook 01. Sel `definitions` berisi utilities, dataset interface dan metrik yang dipakai ulang.
3. Lengkapi notebook 02–04 setelah informasi dataset diterima; saat ini hanya placeholder.
4. Notebook 05: setelah weights/config/dataset siap, ubah `RUN_M0=True`, lalu jalankan. Catat path outputs/M0/<run>.
5. Notebook 06: tinjau training.yaml dan catat setiap perubahan batch/AMP sebelum run. Ubah `RUN_TRAINING=True` untuk training CUDA. Catat outputs/M1/training/<run>.
6. Masih di notebook 06, isi `M0_RUN` dan `TRAINING_RUN`; ubah `RUN_M1=True` untuk inference best.pt. Catat outputs/M1/<run>.
7. Notebook 07 bagian A: pilih kernel **Car RealBasicVSR**, jalankan bootstrap/definitions, aktifkan `RUN_SR=True`. Catat path data/super_resolution/realbasicvsr/<run>.
8. Notebook 07 bagian B: pilih kernel **Car YOLO**, jalankan ulang bootstrap, isi `M1_RUN` dan `SR_RUN`, aktifkan `RUN_M2=True`.

Semua flag RUN disimpan false. **Run All pada notebook yang baru diterima tidak memulai training/inference.** Setelah selesai, kembalikan flag false sebelum membagikan notebook. `load_definitions()` hanya mengeksekusi sel bertag definitions; sel pengaturan/eksekusi eksperimen tidak dimuat. Notebook sumber harus dipercaya sebagaimana kode Python lainnya. Restart kernel dan jalankan bootstrap lagi setelah mengubah definisi.

M1 mengharuskan hash pretrained dari training sama dengan M0. M2 mengambil path checkpoint langsung dari run M1 dan memverifikasi SHA256-nya. Snapshot hash frame asli/GT, manifest, config dan versi Ultralytics memblokir perbandingan yang tidak konsisten. Gunakan file input yang tetap selama run.

## Training dan resume

Konfigurasi awal: YOLOv8s, 30 epoch, batch 16, imgsz 640, AdamW eksplisit, lr0 0.001, weight decay 0.0005, patience 10, seed 42, full-model fine-tuning dan AMP bila lolos pemeriksaan lokal. Tidak ada backbone freeze manual atau hyperparameter search.

Notebook 06 menjelaskan backbone/neck/head, adaptasi satu kelas, losses, backpropagation, AdamW, validation dan early stopping. Scheduler linear (`cos_lr:false`) menuju lrf 0.01, warmup 3 epoch, momentum 0.937, nbs 64, loss weights dan augmentasi dipatok di YAML. Ultralytics melakukan akumulasi gradien dan menyesuaikan effective weight decay terhadap batch/nbs; grup optimizer aktual direkam. Pengaturan tambahan yang diwariskan library tercatat di args.yaml dan resolved_training.json. Hindari memasang albumentations tambahan di environment penelitian karena dapat mengaktifkan augmentasi opsional.

Best checkpoint memakai validation fitness Ultralytics 8.3.40, `0.1*mAP50 + 0.9*mAP50:95` ([kode resmi](https://github.com/ultralytics/ultralytics/blob/v8.3.40/ultralytics/utils/metrics.py)). Callback mencatat epoch pemilihan aktual tanpa bergantung hanya pada pembulatan results.csv. Nilai precision/recall history Ultralytics dapat memakai operating point berbeda dari threshold tetap 0.25 metrik test; jangan mencampurkannya.

Untuk resume setelah terhenti, notebook 06:

```python
RESUME_CHECKPOINT = 'models/M1/<run>/weights/last.pt'
RUN_TRAINING = True
```

Jalankan sel training dengan config dan manifest yang sama. Resume memulihkan optimizer/epoch/scheduler melalui Ultralytics dan menggunakan folder model asal. Salinan best/last/CSV/args sebelum resume disimpan ke resume_history; audit invocation baru ada di outputs/M1/training. Jangan memindahkan folder run di tengah training. Resume dari last.pt setelah run selesai biasanya ditolak karena optimizer sudah di-strip oleh library. Setelah main fine-tuning terdaftar, pemanggilan training baru diblokir; kelanjutannya memakai resume. Tidak ada retraining untuk M2.

## SR, metrik dan benchmark

RealBasicVSR memakai seluruh frame berurutan pada resolusi asli. Default core chunk=20 dan context=5 frame tiap sisi; jumlah input satu window dapat mencapai 30. Hanya core output disimpan, tanpa duplikat atau gabungan video berbeda. `chunk_size:null` memakai sequence penuh; chunk merupakan pendekatan karena state recurrent di-reset antarwindow. Simpan konfigurasi ini saat mengirim hasil. Panjang sequence minimum dua, dimensi input minimum 64×64. PNG hasil x4 menjadi sumber deteksi; video MP4 hanya preview.

YOLO memprediksi satu frame per panggilan dengan `ap_conf=0.001`, `NMS IoU=0.7`, `max_det=300`, `rect:false`, `augment:false`, FP32 dan imgsz=640 untuk seluruh M0–M2. Confidence rendah mempertahankan ranking AP. TP/FP/FN/precision/recall/F1 dihitung ulang menggunakan confidence≥0.25 dan IoU≥0.5. Evaluator yang sama adalah [pycocotools COCOeval bbox](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py), AP IoU 0.50:0.05:0.95, interpolasi recall COCO dan maxDet yang sama. AP memakai seluruh prediksi low-confidence yang disimpan, tetap dibatasi floor dan max_det. Bukan classification accuracy.

Single-class research ID=0 dipetakan ke category internal COCO=1 hanya untuk evaluator. Tidak ada GT menghasilkan AP/recall null, bukan skor sempurna. Tidak ada prediksi tetap menghitung FN. Ground-truth snapshot menyimpan bbox/area original untuk analisis ukuran di tahap berikutnya; belum ada grafik/analisis final. Ignore/partial dieksklusi sebagai frame penuh dan harus dilaporkan, tidak diasumsikan negatif.

Timing YOLO memakai CUDA synchronization sebelum/sesudah predict; warmup 1 frame terpisah. `yolo_predict_seconds` meliputi preprocess+forward+NMS; detail speed dari library tersedia per frame. `detection_stage_seconds` juga meliputi pembacaan dan penyimpanan/visual, tetapi tidak setup/hash awal/metrik. Timing SR meliputi decode, transfer, model, PNG, hash output, dan video opsional, tanpa model loading dan tanpa warmup. Chunk mencatat waktu model tersendiri. Total pipeline M2 menjumlahkan stage SR dari artefak tersimpan dan stage deteksi; ini waktu pemrosesan dua tahap, bukan latency streaming atau waktu jeda pergantian kernel.

FPS deteksi = jumlah semua frame / waktu predict; FPS pipeline = jumlah semua frame / total waktu stage. Memory menyimpan peak allocated/reserved per proses CUDA, bukan seluruh penggunaan sistem. Samakan hardware, proses GPU lain, mode presisi dan opsi penyimpanan visual ketika membandingkan timing. Hash/checkpoint loading dan biaya startup bukan bagian throughput steady stage. Tidak ada quality metrics SR tanpa HR ground truth.

## Output dan handover

| Lokasi | Isi |
|---|---|
| outputs/M0/<run> | metadata/config, environment.txt, manifest snapshot, ground_truth.json, predictions.jsonl, metrics.json, timing.json, examples, log |
| outputs/M1/training/<run> | provenance training, runtime train/val lists/YAML, resolved config, results.csv, training_summary.json, log |
| models/M1/<run> | best.pt, last.pt, results.csv, args.yaml, best_epoch.json, provenance.json, kurva/visual training bawaan Ultralytics |
| outputs/M1/<run> | Artefak inference M1 dengan format yang sama dengan M0 |
| data/super_resolution/realbasicvsr/<run> | PNG SR, sr_manifest.json, timing, metadata/checkpoint hash/Git revision, log |
| outputs/M2/<run> | Artefak inference M2; waktu SR dan deteksi terpisah |

Prediksi per frame menyimpan image/video/sequence/camera/frame_index, GT reference/status, dimensi original, waktu inference, class=0, confidence dan bbox xyxy original. Prediksi di bawah 0.25 tetap tersimpan untuk AP; visual hanya menampilkan ≥0.25. Data GT dan prediksi tidak perlu diproses/training ulang untuk analisis berikutnya.

Kirim kembali **seluruh folder run yang dirujuk**, konfigurasi, versi source notebook yang dipakai, dan models/M1/<run> untuk best.pt/last.pt serta kurva. Sertakan laporan statistik dataset, validation report dan manifest split setelah tahap 02–04 diimplementasikan, catatan perubahan config, hardware, contoh frame/video, timing/FPS dan logs. Dua laporan dataset tersebut belum dibuat secara fiktif sekarang. Untuk reproduksi SR, sertakan provenance dan config/checkpoint identity; PNG besar dapat dipindahkan terpisah dengan manifest/hash tetap utuh.

Folder run selalu unik. Resume adalah kelanjutan eksplisit yang mengubah folder model asal setelah mengarsipkan checkpoint sebelumnya. Jika proses gagal, metadata.status=failed dan exception dicatat. File hasil parsial tidak dipakai sebagai reference_run completed.

## Pengujian

Buka `tests/test_pipeline.ipynb` dengan kernel Car YOLO dan jalankan berurutan. Fungsi dimuat dari notebook, lalu unittest bekerja pada temporary files dan fake models. Tidak ada dataset/weights yang diunduh.

Pengujian saat implementasi: kontrak manifest, label, leakage, numeric ordering/gaps, config/path, x4 bbox, metrik COCO known-answer, TP/FP/FN, AP confidence rendah, empty ground truth, output prediksi, exception logging, run unik, pemilihan fitness dan orchestration M0→M1→SR→M2 dengan **model tiruan**. Pengujian notebook, jumlah lulus dan batas cakupannya dicatat pada notebook test setelah verifikasi terakhir.

Belum diuji: instalasi environment lengkap yang dipatok, CUDA, pembacaan checkpoint pretrained, AMP nyata, training dan resume GPU, forward RealBasicVSR resmi, performa/kualitas SR, ekspor video pada codec/GPU target dan dataset asli. Kelulusan smoke tidak menyatakan pipeline model resmi sudah berhasil end-to-end.

## Troubleshooting

| Gejala | Tindakan |
|---|---|
| Dataset belum disetujui / manifest hilang | Tunggu tahap 02–04, jangan mengganti ready:true hanya untuk melewati guard |
| Missing weights | Letakkan file lokal sesuai YAML; periksa kapitalisasi/path dan asal checkpoint |
| CUDA unavailable | Pilih kernel yang benar, cek driver dan wheel torch CUDA, jalankan notebook 01 |
| no kernel image / unsupported GPU | Stack legacy mungkin tidak mendukung arsitektur GPU baru; kirim model GPU dan driver sebelum memutuskan stack lain |
| mmcv._ext / compiled ops gagal | Cocokkan torch 1.13.x, CUDA 11.7, CPython 3.10 dan mmcv-full 1.7.1; jangan memasang mmcv 2.x |
| out of memory training | Tetapkan batch lebih kecil **sebelum** run utama, simpan config/alasan; jangan memilih berdasarkan test |
| out of memory SR | Tetapkan chunk/context sesuai VRAM dan dokumentasikan sebelum run; jangan resize/downsample sumber |
| AMP dinonaktifkan | Lihat resolved_training.json; periksa hasil numerik dan dokumentasikan amp:false bila perlu |
| SHA256/signature/config mismatch | Periksa run reference, manifest, labels dan weights; jangan menghapus guard konsistensi |
| annotations partial/ignore | Pertahankan status dan laporkan pengecualian; kebijakan region spesifik masih menunggu dataset |
| frame gap / sequence 1 frame | Minta frame context lengkap; jangan mengganti SR video dengan single-frame inference |
| FPS tidak diketahui | Simpan PNG dan nonaktifkan save_video; jangan mengarang FPS default |
| notebook definitions lama | Restart kernel, jalankan bootstrap dan definisi ulang sebelum pemanggilan |
| tests skipped | Instal pycocotools 2.0.8 di kernel aktif, ulangi test; skipped bukan lulus |

## Informasi yang perlu diminta kepada anggota kelompok

- Nama, versi, sumber dan lisensi dataset; screenshot folder sampai level video/sequence/camera.
- Contoh nama frame/video beserta 2–3 file anotasi asli dan dokumentasi formatnya.
- Daftar ID kelas dan definisi car, aturan occlusion/truncation serta minimum ukuran objek.
- Apakah semua car dianotasi; arti label kosong/missing; format ignore region, crowd dan objek sengaja tidak dilabel.
- Identitas kamera/video/sequence, indeks frame awal, gap, resolusi, FPS/time stamps dan variable frame rate bila ada.
- Official split dan potensi overlap konten, ekspor ulang atau kamera yang sama lintas split.
- Model GPU, total VRAM, OS, versi driver/CUDA; lokasi pretrained weights dan commit repo SR.

Setelah informasi tersebut tersedia, tahap 02–04 dan adapter format sumber dapat dilengkapi. Final evaluation dan kesimpulan tetap menunggu hasil eksperimen nyata.
