"""Cek apakah versi Flask berjalan benar.

1) Terminal 1:  pdm run python flask_app/app.py
2) Terminal 2:  pdm run python tools/cek_flask.py

Skrip ini menggambar 3 coretan sederhana (jam, payung, rumah), mengirimnya ke POST /predict,
lalu mencetak tebakan CNN dan baseline MLP serta waktu prediksinya.
"""
import base64
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"


def coretan(nama: str) -> str:
    im = Image.new("RGBA", (320, 320), (255, 255, 255, 255))
    d, w, k = ImageDraw.Draw(im), 9, (0, 0, 0, 255)
    if nama == "jam":
        d.ellipse((60, 60, 260, 260), outline=k, width=w)
        d.line((160, 160, 160, 90), fill=k, width=w)
        d.line((160, 160, 215, 160), fill=k, width=w)
    elif nama == "payung":
        d.arc((50, 70, 270, 250), 180, 360, fill=k, width=w)
        d.line((50, 160, 270, 160), fill=k, width=w)
        d.line((160, 160, 160, 270), fill=k, width=w)
        d.arc((130, 250, 160, 290), 0, 180, fill=k, width=w)
    else:  # rumah
        d.rectangle((80, 150, 240, 270), outline=k, width=w)
        d.line((65, 160, 160, 60), fill=k, width=w)
        d.line((160, 60, 255, 160), fill=k, width=w)
        d.rectangle((140, 205, 180, 270), outline=k, width=w)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    info = json.load(urllib.request.urlopen(f"{URL}/api/info", timeout=10))
    print(f"Server hidup  : {URL}")
    print(f"Model         : {info['model']}")
    print(f"Akurasi test  : CNN {info['cnn_test_accuracy']:.2%} | MLP {info['mlp_test_accuracy']:.2%}")
    print("-" * 64)
    for nama in ["jam", "payung", "rumah"]:
        body = json.dumps({"image": coretan(nama)}).encode()
        req = urllib.request.Request(f"{URL}/predict", data=body, headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=30))
        cnn, mlp = r["top"][0], (r["mlp"][0] if r["mlp"] else {"label": "-", "prob": 0})
        print(f"{nama:7s} -> CNN: {cnn['label']:7s} {cnn['prob']:6.1%} | MLP: {mlp['label']:7s} {mlp['prob']:6.1%} | {r['ms']} ms")
    print("-" * 64)
    print("Flask OK. Buka", URL, "di browser untuk mencoba menggambar sendiri.")


if __name__ == "__main__":
    main()
