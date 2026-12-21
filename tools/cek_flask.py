"""Cek otomatis web Flask model suara.

Pakai (server Flask harus sudah jalan di terminal lain):
    pdm run python tools/cek_flask.py                         # default http://localhost:5000
    pdm run python tools/cek_flask.py http://localhost:5001

Skrip ini:
1. memanggil GET /api/info (server hidup? model apa? akurasi berapa?)
2. mengirim 3 rekaman data test yang disimpan dari Colab ke POST /predict dan membandingkan peluangnya
   dengan prediksi yang dicatat di notebook (bukti model di web = model di Colab)
3. mengirim 12 contoh suara (12 kelas berbeda dari data test) dan menghitung berapa yang tertebak benar
"""
import io
import json
import sys
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000").rstrip("/")
DIR = Path(__file__).resolve().parent.parent / "models" / "sound"


def post_audio(wave: np.ndarray) -> dict:
    buf = io.BytesIO()
    sf.write(buf, wave, 16000, format="WAV", subtype="FLOAT")
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"cek.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n").encode() + buf.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{URL}/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=60))


try:
    info = json.load(urllib.request.urlopen(f"{URL}/api/info", timeout=10))
except Exception as e:
    sys.exit(f"Server tidak bisa dihubungi di {URL} ({e}).\nJalankan dulu: PORT=5001 pdm run python flask_app/app.py")

meta = json.loads((DIR / "meta.json").read_text())
check = json.loads((DIR / "check.json").read_text())
waves = np.load(DIR / "check_wave_first3.npy")
names = meta["labels_id"]

print(f"Server hidup  : {URL}")
print(f"Model         : {info['model']}")
print(f"Akurasi test  : YAMNet {info['yamnet_test_accuracy'] * 100:.2f}% | CNN dari nol {info['cnn_test_accuracy'] * 100:.2f}%")
print("-" * 78)
print("1) Konsistensi dengan notebook (3 rekaman pertama data test, kebetulan semuanya kelas Babi):")
for w, p_nb in zip(waves, check["yamnet_probs"]):
    r = post_audio(w)
    p_srv = {t["label"]: t["prob"] for t in r["top"]}
    top_nb = names[int(np.argmax(p_nb))]
    print(f"   notebook: {top_nb:16s} {max(p_nb) * 100:5.1f}% | server: {r['top'][0]['label']:16s} {r['top'][0]['prob'] * 100:5.1f}% "
          f"| {'SAMA' if r['top'][0]['label'] == top_nb and abs(p_srv[top_nb] - max(p_nb)) < 1e-3 else 'BEDA'}")
print("-" * 78)
print("2) 12 contoh suara dari data test:")
benar = 0
for f in sorted((DIR / "samples").glob("*.wav")):
    asli = names[meta["classes"].index(f.stem)]
    w, _ = sf.read(f, dtype="float32")
    r = post_audio(w)
    top = r["top"][0]
    benar += top["label"] == asli
    print(f"   {asli:18s} -> YAMNet: {top['label']:18s} {top['prob'] * 100:5.1f}% | CNN: {r['cnn'][0]['label']:18s} | {r['ms']:5.1f} ms "
          f"{'benar' if top['label'] == asli else 'SALAH'}")
print("-" * 78)
print(f"{benar}/12 contoh tertebak benar oleh YAMNet (akurasi test keseluruhan {info['yamnet_test_accuracy'] * 100:.1f}%).")
print(f"Buka {URL} di browser untuk mencoba contoh, rekam, atau unggah suara sendiri.")
