"""Logika model untuk dashboard Streamlit dan web Flask.

Model yang dipakai:
- Gambar  : MobileNetV2 (Task 1 Modul 5) -> klasifikasi batu / gunting / kertas
- Teks    : RoBERTa sentimen (Task 2 Modul 5), dijalankan sebagai ONNX int8
- Tabular : FT-Transformer + pre-training (Task 3 Modul 5) -> pendapatan >50K
- Extra   : suara lingkungan ESC-50, YAMNet + classifier (model tambahan Modul 6), CNN dari nol sebagai pembanding
"""
import base64
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _infer(model, x):
    """Panggil model langsung (bukan model.predict).

    model.predict membuat ulang graf TensorFlow setiap ukuran batch berubah
    (1 gambar, 30 baris what-if, ...) sehingga muncul peringatan "retracing"
    dan prediksi pertama tiap ukuran jadi lambat. Untuk input kecil seperti di
    dashboard, memanggil model langsung lebih cepat dan hasilnya sama.
    """
    n = len(x["num"]) if isinstance(x, dict) else len(x)
    if n <= 1024:
        return np.asarray(model(x, training=False))
    parts = [_infer(model, {k: v[i:i + 1024] for k, v in x.items()} if isinstance(x, dict) else x[i:i + 1024])
             for i in range(0, n, 1024)]
    return np.concatenate(parts)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def load_meta(task: str) -> dict:
    with open(MODEL_DIR / task / "meta.json") as f:
        return json.load(f)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ------------------------------------------------------------------ gambar
@lru_cache(maxsize=1)
def image_model():
    import keras
    return keras.models.load_model(MODEL_DIR / "image" / "mobilenetv2_rps.keras", compile=False)


def predict_image(img: Image.Image) -> dict:
    meta = load_meta("image")
    size = tuple(meta["img_size"])
    arr = np.asarray(ImageOps.exif_transpose(img).convert("RGB").resize(size, Image.BILINEAR), dtype="float32")
    probs = _infer(image_model(), arr[None].astype("float32"))[0]
    return dict(zip(meta["class_names"], probs.astype(float)))


# ------------------------------------------------------------------ teks
def _onnx_path() -> Path:
    """Model ONNX dipecah <100 MB per bagian agar muat di GitHub; digabung saat pertama dipakai."""
    full = MODEL_DIR / "text" / "roberta_sentiment_int8.onnx"
    if full.exists():
        return full
    parts = sorted((MODEL_DIR / "text").glob("roberta_sentiment_int8.onnx.part*"))
    target = Path("/tmp") / full.name
    if not target.exists():
        with open(target, "wb") as out:
            for p in parts:
                out.write(p.read_bytes())
    return target


@lru_cache(maxsize=1)
def text_session():
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(_onnx_path()), opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def text_tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_DIR / "text" / "tokenizer" / "tokenizer.json"))
    tok.enable_truncation(max_length=load_meta("text")["max_len"])
    tok.no_padding()
    return tok


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", str(t).lower()).strip()   # sama seperti preprocessing Task 2


def predict_texts(texts: list[str]) -> np.ndarray:
    """Probabilitas [negative, neutral, positive] untuk tiap teks."""
    tok, sess = text_tokenizer(), text_session()
    out = []
    for i in range(0, len(texts), 32):
        encs = tok.encode_batch([clean_text(t) for t in texts[i:i + 32]])
        n = load_meta("text")["max_len"]   # padding 128 seperti saat training & verifikasi ONNX di Colab
        ids = np.full((len(encs), n), 1, dtype="int64")      # 1 = <pad> RoBERTa
        mask = np.zeros((len(encs), n), dtype="int64")
        for r, e in enumerate(encs):
            ids[r, :len(e.ids)] = e.ids
            mask[r, :len(e.ids)] = 1
        logits = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        out.append(softmax(logits))
    return np.concatenate(out)


def predict_text(text: str) -> dict:
    labels = load_meta("text")["labels"]
    return dict(zip(labels, predict_texts([text])[0].astype(float)))


def text_tokens(text: str) -> list[str]:
    return text_tokenizer().encode(clean_text(text)).tokens


# ------------------------------------------------------------------ tabular
@lru_cache(maxsize=1)
def tabular_prep() -> dict:
    with open(MODEL_DIR / "tabular" / "preprocessing.json") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def tabular_model():
    """Membangun ulang arsitektur FT-Transformer persis seperti Task 3, lalu memuat bobotnya."""
    import keras
    from keras import layers

    p = tabular_prep()
    d, n_blocks, n_heads = p["arch"]["d_token"], p["arch"]["n_blocks"], p["arch"]["n_heads"]
    n_num, n_cat, vocab = len(p["num_idxs"]), len(p["cat_idxs"]), p["vocab"]

    class NumericTokenizer(layers.Layer):
        def __init__(self, n_features, d, **kw):
            super().__init__(**kw)
            self.n_features, self.d = n_features, d

        def build(self, input_shape):
            self.w = self.add_weight(name="w", shape=(self.n_features, self.d), initializer="glorot_uniform")
            self.b = self.add_weight(name="b", shape=(self.n_features, self.d), initializer="zeros")

        def call(self, x):
            return x[..., None] * self.w + self.b

    class CLSToken(layers.Layer):
        def __init__(self, d, **kw):
            super().__init__(**kw)
            self.d = d

        def build(self, input_shape):
            self.cls = self.add_weight(name="cls", shape=(1, 1, self.d), initializer="glorot_uniform")

        def call(self, x):
            cls = keras.ops.zeros_like(x[:, :1, :]) + self.cls
            return keras.ops.concatenate([cls, x], axis=1)

    def block(x, i):
        h = layers.LayerNormalization(name=f"ln_attn_{i}")(x)
        h = layers.MultiHeadAttention(num_heads=n_heads, key_dim=d // n_heads, dropout=0.1, name=f"attention_{i}")(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(name=f"ln_ffn_{i}")(x)
        h = layers.Dense(d * 2, activation="gelu", name=f"ffn_in_{i}")(h)
        h = layers.Dropout(0.1)(h)
        h = layers.Dense(d, name=f"ffn_out_{i}")(h)
        return layers.Add()([x, h])

    num_in = keras.Input((n_num,), name="num")
    cat_in = keras.Input((n_cat,), dtype="int32", name="cat")
    tokens = layers.Concatenate(axis=1)([
        NumericTokenizer(n_num, d, name="numeric_tokenizer")(num_in),
        layers.Embedding(vocab, d, name="categorical_embedding")(cat_in),
    ])
    tokens = CLSToken(d, name="cls_token")(tokens)
    for i in range(n_blocks):
        tokens = block(tokens, i)
    encoder = keras.Model([num_in, cat_in], tokens, name="ft_transformer_encoder")

    c_num = keras.Input((n_num,), name="num")
    c_cat = keras.Input((n_cat,), dtype="int32", name="cat")
    z = encoder([c_num, c_cat])
    cls = layers.LayerNormalization(name="cls_norm")(z[:, 0, :])
    h = layers.Dense(64, activation="relu", name="head_dense")(cls)
    h = layers.Dropout(0.2)(h)
    out = layers.Dense(1, activation="sigmoid", name="income_output")(h)
    clf = keras.Model([c_num, c_cat], out, name="ft_transformer_classifier")
    clf.load_weights(MODEL_DIR / "tabular" / "ft_transformer.weights.h5")
    return clf


def tabular_encode(rows: list[dict]) -> np.ndarray:
    """Data mentah -> matriks fitur terenkode & ternormalisasi (urutan kolom = FEATURES)."""
    p = tabular_prep()
    X = np.zeros((len(rows), len(p["features"])), dtype="float64")
    for r, row in enumerate(rows):
        for j, f in enumerate(p["features"]):
            v = row.get(f)
            if f in p["cat_cols"]:
                classes = p["encoders"][f]
                v = "Unknown" if v in (None, "") else str(v)
                X[r, j] = classes.index(v) if v in classes else (classes.index("Unknown") if "Unknown" in classes else 0)
            else:
                v = float(v)
                X[r, j] = np.log1p(v) if f in p["log1p_cols"] else v
    num = p["num_idxs"]
    X[:, num] = (X[:, num] - np.array(p["scaler_mean"])) / np.array(p["scaler_scale"])
    return X


def tabular_inputs(X: np.ndarray) -> dict:
    p = tabular_prep()
    return {"num": X[:, p["num_idxs"]].astype("float32"),
            "cat": (np.rint(X[:, p["cat_idxs"]]).astype("int32") + np.array(p["cat_offsets"])).astype("int32")}


def predict_tabular(rows: list[dict]) -> np.ndarray:
    """Probabilitas pendapatan >50K untuk tiap baris data mentah."""
    return _infer(tabular_model(), tabular_inputs(tabular_encode(rows))).ravel()


# ------------------------------------------------------------------ extra: suara lingkungan (ESC-50)
SR = 16000            # YAMNet dan CNN memakai audio 16 kHz mono
CLIP = 5 * SR         # CNN menerima tepat 5 detik (sama dengan rekaman ESC-50)
MAX_SECONDS = 30      # audio yang lebih panjang dipotong supaya prediksi tetap cepat


@lru_cache(maxsize=1)
def sound_model():
    """SavedModel gabungan YAMNet + classifier. Input: gelombang 16 kHz. Output: probs, embedding, spectrogram."""
    import tensorflow as tf
    return tf.saved_model.load(str(MODEL_DIR / "sound" / "sound_yamnet"))


@lru_cache(maxsize=1)
def sound_cnn():
    """CNN dari nol (baseline) pada log-mel spectrogram."""
    import keras
    return keras.models.load_model(MODEL_DIR / "sound" / "sound_cnn.keras", compile=False)


def sound_param_count() -> int:
    """Jumlah angka bobot di SavedModel YAMNet + classifier (dibaca dari checkpoint-nya)."""
    import tensorflow as tf
    path = str(MODEL_DIR / "sound" / "sound_yamnet" / "variables" / "variables")
    return sum(int(np.prod(shape)) for name, shape in tf.train.list_variables(path) if shape)


def load_audio(data: bytes | str | Path) -> np.ndarray:
    """Baca wav/flac/ogg/mp3 -> mono float32 16 kHz (cara yang sama dengan notebook: soundfile + resample_poly)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else str(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    return np.asarray(x[:MAX_SECONDS * SR], dtype="float32")


def fit_clip(wave: np.ndarray) -> np.ndarray:
    """Untuk CNN: ambil 5 detik di tengah, atau tambahkan hening di belakang kalau lebih pendek."""
    if len(wave) >= CLIP:
        start = (len(wave) - CLIP) // 2
        return wave[start:start + CLIP]
    return np.pad(wave, (0, CLIP - len(wave)))


def logmel(wave: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram 498 x 64, sama persis dengan fungsi logmel di notebook."""
    import tensorflow as tf
    stft = tf.signal.stft(tf.constant(wave, tf.float32), frame_length=400, frame_step=160, fft_length=512)
    mel_w = tf.signal.linear_to_mel_weight_matrix(64, 257, SR, 60.0, 7800.0)
    return tf.math.log(tf.tensordot(tf.abs(stft), mel_w, 1) + 1e-6).numpy()


def predict_sound(wave: np.ndarray) -> tuple[dict, np.ndarray]:
    """YAMNet + classifier. Mengembalikan peluang 50 kelas (nama Indonesia) dan log-mel spectrogram YAMNet."""
    import tensorflow as tf
    out = sound_model().predict(tf.constant(wave, tf.float32))
    names = load_meta("sound")["labels_id"]
    return dict(zip(names, out["probs"].numpy().astype(float))), out["spectrogram"].numpy()


def predict_sound_cnn(wave: np.ndarray) -> dict:
    spec = logmel(fit_clip(wave))[None, ..., None]
    probs = _infer(sound_cnn(), spec)[0]
    return dict(zip(load_meta("sound")["labels_id"], probs.astype(float)))


def sound_group(label: str) -> str:
    m = load_meta("sound")
    return m["groups"][m["group_of"][m["labels_id"].index(label)]]


def wav_bytes(wave: np.ndarray) -> bytes:
    """Gelombang float32 -> file WAV 16-bit di memori (untuk pemutar audio)."""
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.clip(wave, -1, 1), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def load_json(task: str, name: str) -> dict | None:
    path = MODEL_DIR / task / name
    return json.loads(path.read_text()) if path.exists() else None


def model_files_size(task: str) -> int:
    """Total ukuran file model (byte) untuk satu task, tanpa contoh gambar & file cek."""
    skip = ("check", "meta", "samples", "tokenizer", "embedding", "baseline", "sound_cnn")
    return sum(p.stat().st_size for p in (MODEL_DIR / task).rglob("*")
               if p.is_file() and not any(s in str(p.relative_to(MODEL_DIR / task)) for s in skip))
