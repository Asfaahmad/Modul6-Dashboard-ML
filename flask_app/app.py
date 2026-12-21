"""Versi Flask untuk model tambahan (Tebak Suara Lingkungan, ESC-50).

Jalankan dari folder utama proyek:
    PORT=5001 pdm run python flask_app/app.py      ->  http://localhost:5001
    (di Mac, port 5000 sering dipakai AirPlay Receiver)

Endpoint:
    GET  /                 halaman web (rekam / unggah / contoh suara + hasil YAMNet vs CNN)
    GET  /api/info         info model (kelas, akurasi) -> untuk cek server hidup
    GET  /samples/<nama>   file contoh suara dari data test
    POST /predict          file audio (form field "audio": wav/mp3/ogg/flac) -> tebakan YAMNet, tebakan CNN, spectrogram
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import inference as inf  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024          # file audio maksimal 15 MB
META = inf.load_meta("sound")
SAMPLE_DIR = inf.MODEL_DIR / "sound" / "samples"
ORDER = ["dog", "rooster", "cat", "rain", "thunderstorm", "crying_baby", "coughing", "siren", "church_bells",
         "clock_alarm", "car_horn", "door_wood_knock"]
SAMPLES = [(p.name, META["labels_id"][META["classes"].index(p.stem)])
           for p in sorted(SAMPLE_DIR.glob("*.wav"), key=lambda p: ORDER.index(p.stem) if p.stem in ORDER else 99)]


def rank(probs: dict, k: int = 5) -> list[dict]:
    return [{"label": n, "prob": round(float(v), 4)} for n, v in sorted(probs.items(), key=lambda kv: -kv[1])[:k]]


@app.get("/")
def index():
    return render_template("index.html", acc=META["test_accuracy"], cnn=META["cnn"]["accuracy"],
                           top3=META["yamnet"]["top3_accuracy"], groups=META["groups"], samples=SAMPLES,
                           streamlit_url="https://modul6-dashboard-ml-7hbzftrm4juwa8yl7nowhh.streamlit.app")


@app.get("/api/info")
def info():
    return jsonify({"model": META["model"], "baseline": META["baseline"], "dataset": META["dataset"],
                    "classes": META["labels_id"], "yamnet_test_accuracy": META["test_accuracy"],
                    "cnn_test_accuracy": META["cnn"]["accuracy"], "sample_rate": inf.SR})


@app.get("/samples/<path:name>")
def sample(name):
    if name not in {n for n, _ in SAMPLES}:
        abort(404)
    return send_from_directory(SAMPLE_DIR, name, mimetype="audio/wav")


@app.post("/predict")
def predict():
    f = request.files.get("audio")
    if f is None:
        return jsonify({"error": "kirim file audio di field 'audio'"}), 400
    try:
        wave = inf.load_audio(f.read())
    except Exception:
        return jsonify({"error": "format audio tidak dikenali (pakai wav, mp3, ogg, atau flac)"}), 400
    if len(wave) < inf.SR // 2 or float(np.abs(wave).max()) < 1e-4:
        return jsonify({"error": "suara terlalu pendek atau hening"}), 400
    t0 = time.perf_counter()
    probs, spec = inf.predict_sound(wave)
    ms = (time.perf_counter() - t0) * 1000
    cnn = inf.predict_sound_cnn(wave)
    top = max(probs, key=probs.get)
    step = max(1, len(spec) // 160)                       # spectrogram diperkecil untuk digambar di browser
    small = spec[::step]
    small = (255 * (small - small.min()) / (np.ptp(small) + 1e-6)).astype(int)
    return jsonify({"top": rank(probs), "cnn": rank(cnn, 3), "group": inf.sound_group(top),
                    "seconds": round(len(wave) / inf.SR, 2), "ms": round(ms, 1), "spectrogram": small.T[::-1].tolist()})


if __name__ == "__main__":
    inf.sound_model()          # muat model sekali saat server dinyalakan, bukan setiap request
    inf.sound_cnn()
    port = int(os.environ.get("PORT", 5000))
    print(f"Buka http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
