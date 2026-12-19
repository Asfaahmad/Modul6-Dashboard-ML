# Dashboard ML Modul 6 — Web Model Deployment

**Asfa Ahmad · 202310370311203** · Praktikum Machine Learning, Informatika UMM

Dashboard Streamlit yang menggabungkan semua model Modul 5 (gambar, teks, tabular), ditambah satu model baru dengan dataset baru yang juga tersedia sebagai web Flask.

**Demo:** https://modul6-dashboard-ml-7hbzftrm4juwa8yl7nowhh.streamlit.app

Fitur tampilan: halaman pembuka beranimasi, etalase pemilihan model (bisa digeser dengan tombol panah ← →, Enter untuk membuka, Esc untuk kembali), navigasi pil melayang tanpa sidebar, latar animasi berbeda di tiap halaman,
kartu identitas model (parameter, ukuran file, waktu prediksi yang diukur langsung), tab *Coba / Cara kerja / Performa*,
perbandingan CNN vs baseline MLP pada coretan yang sama, dan peta data coretan (t-SNE) di halaman Evaluasi.

| Halaman | Model | Data | Yang bisa dicoba |
|---|---|---|---|
| Gambar | MobileNetV2 (transfer learning ImageNet) | Rock-Paper-Scissors (`citra.zip`) | upload, kamera, atau contoh data test |
| Teks | RoBERTa sentimen (fine-tuned, ONNX int8) | Ulasan produk (`teks.csv`) | satu ulasan, atau banyak ulasan dari CSV |
| Tabular | FT-Transformer + pre-training self-supervised | Adult income (`tabular.csv`) | form input + simulasi *what-if* |
| Tebak Coretan (extra) | CNN dari nol (+ baseline MLP) | Google Quick, Draw! (10 kelas) | menggambar di kanvas, tantangan acak, CNN vs MLP |
| Evaluasi | semua | data test | perbandingan model, peta data coretan, confusion matrix, kesalahan paling sering, kurva training |

## Menjalankan di laptop (PDM)

```bash
pdm install
pdm run streamlit run streamlit_app.py     # dashboard  -> http://localhost:8501
pdm run python flask_app/app.py
# cek otomatis (di terminal kedua): pdm run python tools/cek_flask.py            # versi Flask -> http://localhost:5000
```

Tanpa PDM: `pip install -r requirements.txt`, lalu perintah yang sama tanpa `pdm run`.

## Cara model disimpan dan dimuat

| Model | File | Kenapa begitu |
|---|---|---|
| MobileNetV2 | `models/image/mobilenetv2_rps.keras` | format bawaan Keras 3, langsung `load_model` |
| RoBERTa | `models/text/roberta_sentiment_int8.onnx.part*` + `tokenizer/` | TF RoBERTa memakai `tf_keras` yang bentrok dengan Keras 3; diubah ke ONNX dan dikompres int8 (~4× lebih kecil). Dipecah <100 MB karena batas file GitHub, digabung otomatis saat aplikasi jalan |
| FT-Transformer | `models/tabular/ft_transformer.weights.h5` + `preprocessing.json` | punya layer custom, jadi arsitektur dibangun ulang di `core/inference.py` lalu bobot dimuat; encoder, scaler, log1p, dan offset kategori disimpan sebagai JSON |
| CNN coretan | `models/doodle/doodle_cnn.keras` | format bawaan Keras 3 |

Semua model dimuat sekali dengan `@st.cache_resource` dan memakai preprocessing yang sama persis dengan saat training.

## Struktur

```
├── streamlit_app.py            # dashboard (6 halaman + halaman pembuka)
├── ui/style.py, ui/parts.py    # CSS tema & animasi, potongan HTML (angka menghitung, label diacak, cincin)
├── core/inference.py           # load model + preprocessing + prediksi (dipakai Streamlit & Flask)
├── components/doodle_canvas/   # kanvas gambar (custom component Streamlit)
├── flask_app/                  # versi Flask untuk extra model
├── models/                     # model & metadata hasil Colab
├── pyproject.toml              # PDM
└── requirements.txt            # untuk Streamlit Community Cloud
```

## Sumber data
- Modul 5 assignment dataset (citra, teks, tabular) dari asisten praktikum.
- Google Creative Lab, *The Quick, Draw! Dataset* — https://github.com/googlecreativelab/quickdraw-dataset (CC BY 4.0).
