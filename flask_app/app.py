"""Versi Flask untuk model tambahan (Tebak Coretan, Quick, Draw!).

Jalankan dari folder utama proyek:
    pdm run python flask_app/app.py      ->  http://localhost:5000
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import inference as inf  # noqa: E402

app = Flask(__name__)
META = inf.load_meta("doodle")


@app.get("/")
def index():
    return render_template("index.html", labels=META["labels_id"], acc=META["test_accuracy"],
                           mlp=META["baseline_mlp_accuracy"], n=META["n_per_class"] * len(META["classes"]))


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    if "image" not in data:
        return jsonify({"error": "gambar kosong"}), 400
    probs, arr = inf.predict_doodle(inf.image_from_data_url(data["image"]))
    if not probs:
        return jsonify({"error": "kanvas kosong"}), 400
    top = sorted(probs.items(), key=lambda kv: -kv[1])
    return jsonify({"top": [{"label": k, "prob": round(v, 4)} for k, v in top],
                    "bitmap": (arr * 255).astype(int).tolist()})


if __name__ == "__main__":
    inf.doodle_model()            # muat model sekali saat server dinyalakan
    app.run(host="0.0.0.0", port=5000, debug=False)
