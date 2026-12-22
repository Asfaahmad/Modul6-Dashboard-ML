# Dashboard ML Modul 6 — Web Model Deployment

**Asfa Ahmad · 202310370311203** · Praktikum Machine Learning, Informatika UMM

Dashboard Streamlit yang menggabungkan semua model Modul 5 (gambar, teks, tabular), ditambah satu model baru dengan dataset baru yang juga tersedia sebagai web Flask.

**Demo:** https://modul6-dashboard-ml-7hbzftrm4juwa8yl7nowhh.streamlit.app

[![Etalase pemilihan model](docs/etalase.jpg)](https://modul6-dashboard-ml-7hbzftrm4juwa8yl7nowhh.streamlit.app)

| Tebak Suara | Evaluasi |
|---|---|
| ![Halaman Tebak Suara menebak rekaman sirene](docs/tebak-suara.jpg) | ![Peta t-SNE data suara di halaman Evaluasi](docs/evaluasi.jpg) |

> **In English:** a Streamlit dashboard that serves four deep learning models in the browser: hand gesture images (MobileNetV2), review sentiment (RoBERTa, ONNX int8), income prediction (FT-Transformer), and 50 environmental sounds (YAMNet + classifier, 78.5% test accuracy on ESC-50 fold 5, versus 49.75% for a CNN trained from scratch). Record a sound with your microphone and see what the model hears. The sound model also runs as a separate Flask app.

Fitur tampilan: halaman pembuka beranimasi, etalase pemilihan model (bisa digeser dengan tombol panah ← →, Enter untuk membuka, Esc untuk kembali), navigasi pil melayang tanpa sidebar, latar animasi berbeda di tiap halaman,
kartu identitas model (parameter, ukuran file, waktu prediksi yang diukur langsung), tab *Coba / Cara kerja / Performa*,
perbandingan YAMNet vs CNN dari nol pada suara yang sama, dan peta data suara (t-SNE) di halaman Evaluasi.

| Halaman | Model | Data | Yang bisa dicoba |
|---|---|---|---|
| Gambar | MobileNetV2 (transfer learning ImageNet) | Rock-Paper-Scissors (`citra.zip`) | upload, kamera, atau contoh data test |
| Teks | RoBERTa sentimen (fine-tuned, ONNX int8) | Ulasan produk (`teks.csv`) | satu ulasan, atau banyak ulasan dari CSV |
| Tabular | FT-Transformer + pre-training self-supervised | Adult income (`tabular.csv`) | form input + simulasi *what-if* |
| Tebak Suara (extra) | YAMNet (AudioSet) + classifier, pembanding CNN dari nol | ESC-50 (2.000 rekaman, 50 suara lingkungan) | contoh data test, rekam mikrofon, unggah file; YAMNet vs CNN |
| Evaluasi | semua | data test | perbandingan model, peta data suara, confusion matrix, kesalahan paling sering, kurva training |

## Menjalankan di laptop (PDM)

```bash
pdm install
pdm run streamlit run streamlit_app.py     # dashboard  -> http://localhost:8501
PORT=5001 pdm run python flask_app/app.py # versi Flask -> http://localhost:5001 (port 5000 di Mac dipakai AirPlay)
pdm run python tools/cek_flask.py http://localhost:5001   # cek otomatis, di terminal kedua
```

Tanpa PDM: `pip install -r requirements.txt`, lalu perintah yang sama tanpa `pdm run`.

## Cara model disimpan dan dimuat

| Model | File | Kenapa begitu |
|---|---|---|
| MobileNetV2 | `models/image/mobilenetv2_rps.keras` | format bawaan Keras 3, langsung `load_model` |
| RoBERTa | `models/text/roberta_sentiment_int8.onnx.part*` + `tokenizer/` | TF RoBERTa memakai `tf_keras` yang bentrok dengan Keras 3; diubah ke ONNX dan dikompres int8 (~4× lebih kecil). Dipecah <100 MB karena batas file GitHub, digabung otomatis saat aplikasi jalan |
| FT-Transformer | `models/tabular/ft_transformer.weights.h5` + `preprocessing.json` | punya layer custom, jadi arsitektur dibangun ulang di `core/inference.py` lalu bobot dimuat; encoder, scaler, log1p, dan offset kategori disimpan sebagai JSON |
| YAMNet + classifier | `models/sound/sound_yamnet/` (SavedModel) | YAMNet dan classifier digabung jadi satu SavedModel: input gelombang 16 kHz, output peluang 50 kelas + spectrogram |
| CNN suara (pembanding) | `models/sound/sound_cnn.keras` | format bawaan Keras 3, normalisasi ada di dalam model; log-mel dihitung dengan `tf.signal` yang sama seperti di notebook |

Semua model dimuat sekali dengan `@st.cache_resource` dan memakai preprocessing yang sama persis dengan saat training.

## Struktur

```
├── streamlit_app.py            # dashboard (6 halaman + halaman pembuka)
├── ui/style.py, ui/parts.py    # CSS tema & animasi, potongan HTML (angka menghitung, label diacak)
├── ui/charts.py                # grafik beranimasi halaman Evaluasi (batang, confusion matrix, kurva, peta t-SNE)
├── core/inference.py           # load model + preprocessing + prediksi (dipakai Streamlit & Flask)
├── components/etalase, hotkeys # etalase pemilihan model & tombol Esc (custom component Streamlit)
├── flask_app/                  # versi Flask untuk extra model
├── tools/cek_flask.py          # cek otomatis server Flask terhadap hasil notebook
├── tools/ambil_model_suara.py  # merapikan meta.json hasil ekspor Colab
├── models/                     # model & metadata hasil Colab
├── docs/                       # screenshot untuk README ini
├── pyproject.toml              # PDM
└── requirements.txt            # untuk Streamlit Community Cloud
```

## Sumber data
- Modul 5 assignment dataset (citra, teks, tabular) dari asisten praktikum.
- K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015 — https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0). Contoh suara di `models/sound/samples` berasal dari fold 5 dataset ini.
- YAMNet (Google, pre-trained AudioSet) — https://www.kaggle.com/models/google/yamnet
