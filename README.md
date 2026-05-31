# AI Digit Recognition

Aplikasi Python untuk mengenali angka tulisan tangan 0-9. Model dilatih dari dataset
**MNIST** (28x28, 70.000 contoh tulisan tangan asli) sehingga jauh lebih akurat untuk
mengenali angka yang digambar dengan mouse dibanding dataset `digits` 8x8.

## Yang Dibutuhkan

- Python 3.10 atau lebih baru
- Dependency di `requirements.txt`
- `tkinter` untuk GUI. Di Windows biasanya sudah ikut bersama Python.
- Koneksi internet **satu kali** saat pertama dijalankan untuk mengunduh dataset MNIST
  (±11 MB). Dataset disimpan di folder `mnist_data/` dan tidak diunduh ulang.

## Cara Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py
```

Saat pertama dijalankan, aplikasi akan mengunduh MNIST, melatih model, lalu membuat
file `digit_model.joblib` secara otomatis (sekitar 30-60 detik). Proses ini hanya terjadi
sekali; berikutnya model langsung dimuat dari cache.

## Perintah Tambahan

```powershell
python main.py --train
python main.py --evaluate
python main.py --force-train
```

- `--train`: melatih model tanpa membuka GUI.
- `--evaluate`: menampilkan akurasi dan classification report.
- `--force-train`: melatih ulang model sebelum membuka GUI.
