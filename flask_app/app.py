"""Versi Flask untuk model tambahan (Tebak Coretan, Quick, Draw!).

Jalankan dari folder utama proyek:
    pdm run python flask_app/app.py      ->  http://localhost:5000

Endpoint:
    GET  /            halaman web (kanvas + hasil CNN vs baseline MLP)
    GET  /api/info    info model (kelas, akurasi) -> untuk cek server hidup
    POST /predict     {"image": "<data URL PNG>"} -> tebakan CNN, tebakan MLP, bitmap 28x28
"""
import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import inference as inf  # noqa: E402

app = Flask(__name__)
META = inf.load_meta("doodle")
MLP_META = inf.load_json("doodle", "baseline_mlp_meta.json") or {}
MLP_ACC = MLP_META.get("test_accuracy", META["baseline_mlp_accuracy"])


@app.get("/")
def index():
    return render_template("index.html", labels=META["labels_id"], acc=META["test_accuracy"], mlp=MLP_ACC,
                           n=META["n_per_class"] * len(META["classes"]),
                           streamlit_url="https://modul6-dashboard-ml-7hbzftrm4juwa8yl7nowhh.streamlit.app")


@app.get("/api/info")
def info():
    return jsonify({"model": META["model"], "classes": META["labels_id"], "cnn_test_accuracy": META["test_accuracy"],
                    "mlp_test_accuracy": MLP_ACC, "mlp_available": inf.doodle_mlp() is not None})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    if "image" not in data:
        return jsonify({"error": "gambar kosong"}), 400
    t0 = time.perf_counter()
    probs, arr = inf.predict_doodle(inf.image_from_data_url(data["image"]))
    if not probs:
        return jsonify({"error": "kanvas kosong"}), 400
    ms = (time.perf_counter() - t0) * 1000
    mlp = inf.predict_doodle_mlp(arr)
    rank = lambda p: [{"label": k, "prob": round(float(v), 4)} for k, v in sorted(p.items(), key=lambda kv: -kv[1])]
    return jsonify({"top": rank(probs), "mlp": rank(mlp) if mlp else [], "ms": round(ms, 1),
                    "bitmap": (arr * 255).astype(int).tolist()})


if __name__ == "__main__":
    inf.doodle_model()            # muat model sekali saat server dinyalakan
    inf.doodle_mlp()
    # Di Mac, port 5000 sering dipakai AirPlay Receiver -> jalankan dengan PORT=5001
    port = int(os.environ.get("PORT", 5000))
    print(f"Buka http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
