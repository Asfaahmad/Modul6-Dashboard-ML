"""Rapikan file hasil ekspor Colab (MyDrive/modul6_export/sound) sebelum dimasukkan ke models/sound.

meta.json dari notebook menyimpan metrik YAMNet & CNN terpisah. Dashboard membaca kunci yang sama untuk semua
model (test_accuracy, macro_f1, history), jadi kunci itu ditambahkan di sini tanpa mengubah angka aslinya.
"""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "models/sound/meta.json")
m = json.loads(path.read_text())
m["test_accuracy"] = m["yamnet"]["accuracy"]
m["macro_f1"] = m["yamnet"]["macro_f1"]
if "yamnet" in m.get("history", {}):
    m["history_cnn"] = m["history"]["cnn"]
    m["history"] = m["history"]["yamnet"]
path.write_text(json.dumps(m, indent=1, ensure_ascii=False))
print("meta.json siap:", {k: m[k] for k in ("test_accuracy", "macro_f1")}, "| CNN", m["cnn"])
