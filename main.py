"""
Aplikasi AI Digit Recognition sederhana.

Fitur:
- Melatih model dari dataset MNIST (28x28, tulisan tangan asli).
- Menyimpan model ke file digit_model.joblib.
- Membuka GUI Tkinter untuk menggambar angka 0-9 dan memprediksinya.
- Menyediakan mode CLI untuk training dan evaluasi.

Catatan: saat pertama kali dijalankan, aplikasi mengunduh dataset MNIST
(±11 MB) dan menyimpannya di folder mnist_data/, jadi butuh koneksi internet
satu kali. Setelah itu dataset dan model tersimpan secara lokal (offline).

Jalankan:
    python main.py
    python main.py --train
    python main.py --evaluate
"""

from __future__ import annotations

import argparse
import gzip
import struct
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import numpy as np
from scipy.ndimage import center_of_mass, gaussian_filter, shift
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "digit_model.joblib"
MNIST_DIR = APP_DIR / "mnist_data"
RANDOM_STATE = 42

# Ukuran gambar MNIST: 28x28 = 784 fitur.
INPUT_SIZE = 28
N_FEATURES = INPUT_SIZE * INPUT_SIZE

# Mirror untuk mengunduh MNIST (dicoba berurutan).
MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


@dataclass
class ModelInfo:
    model: MLPClassifier
    accuracy: float
    report: str
    trained_at: str


# --------------------------------------------------------------------------- #
# Dataset MNIST
# --------------------------------------------------------------------------- #
def _download_mnist(filename: str) -> Path:
    """Mengunduh satu file MNIST (dengan cache lokal)."""
    target = MNIST_DIR / filename
    if target.exists() and target.stat().st_size > 0:
        return target

    errors = []
    for base in MNIST_MIRRORS:
        url = base + filename
        try:
            print(f"Mengunduh {filename} ...", file=sys.stderr)
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            target.write_bytes(data)
            return target
        except Exception as exc:  # noqa: BLE001 - laporkan semua mirror yang gagal
            errors.append(f"{url} -> {exc}")

    raise RuntimeError(
        "Gagal mengunduh dataset MNIST. Pastikan ada koneksi internet "
        "saat pertama kali dijalankan.\n" + "\n".join(errors)
    )


def _read_idx_images(path: Path) -> np.ndarray:
    """Membaca file gambar IDX MNIST menjadi array (n, 784) skala 0-1."""
    with gzip.open(path, "rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"File gambar MNIST tidak valid: {path}")
        buffer = file.read(count * rows * cols)
    images = np.frombuffer(buffer, dtype=np.uint8).reshape(count, rows * cols)
    return images.astype(np.float32) / 255.0


def _read_idx_labels(path: Path) -> np.ndarray:
    """Membaca file label IDX MNIST menjadi array (n,)."""
    with gzip.open(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"File label MNIST tidak valid: {path}")
        buffer = file.read(count)
    return np.frombuffer(buffer, dtype=np.uint8)


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Memuat dataset MNIST (mengunduh bila belum ada)."""
    MNIST_DIR.mkdir(exist_ok=True)
    paths = {key: _download_mnist(name) for key, name in MNIST_FILES.items()}
    x_train = _read_idx_images(paths["train_images"])
    y_train = _read_idx_labels(paths["train_labels"])
    x_test = _read_idx_images(paths["test_images"])
    y_test = _read_idx_labels(paths["test_labels"])
    return (x_train, y_train), (x_test, y_test)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model() -> MLPClassifier:
    """Membuat model klasifikasi digit (jaringan saraf sederhana)."""
    return MLPClassifier(
        hidden_layer_sizes=(128,),
        activation="relu",
        alpha=1e-4,
        max_iter=40,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=RANDOM_STATE,
    )


def train_model(save_path: Path = MODEL_PATH) -> ModelInfo:
    """Melatih model dari MNIST dan menyimpan hasilnya ke disk."""
    (x_train, y_train), (x_test, y_test) = load_mnist()

    print("Melatih model (mohon tunggu)...", file=sys.stderr)
    model = build_model()
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    info = ModelInfo(
        model=model,
        accuracy=accuracy,
        report=report,
        trained_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    joblib.dump(
        {
            "model": info.model,
            "accuracy": info.accuracy,
            "report": info.report,
            "trained_at": info.trained_at,
            "input_size": INPUT_SIZE,
        },
        save_path,
    )
    return info


def model_info_from_payload(payload: object) -> ModelInfo:
    """Mengubah data dari joblib menjadi ModelInfo."""
    if isinstance(payload, ModelInfo):
        return payload

    if isinstance(payload, dict):
        return ModelInfo(
            model=payload["model"],
            accuracy=float(payload["accuracy"]),
            report=str(payload["report"]),
            trained_at=str(payload["trained_at"]),
        )

    raise ValueError("Format file model tidak dikenali.")


def load_or_train_model(force_train: bool = False) -> ModelInfo:
    """Memuat model jika kompatibel, atau melatih model baru."""
    if not force_train and MODEL_PATH.exists():
        try:
            payload = joblib.load(MODEL_PATH)
            # Hanya pakai cache bila formatnya cocok dengan model MNIST 28x28.
            if isinstance(payload, dict) and int(payload.get("input_size", 0)) == INPUT_SIZE:
                return model_info_from_payload(payload)
        except (AttributeError, ValueError, KeyError, TypeError):
            pass  # cache rusak / model lama -> latih ulang

    return train_model(MODEL_PATH)


# --------------------------------------------------------------------------- #
# Pra-pemrosesan gambar canvas -> fitur MNIST
# --------------------------------------------------------------------------- #
def _area_resize(image: np.ndarray, new_height: int, new_width: int) -> np.ndarray:
    """Resize gambar 2D ke (new_height, new_width) memakai rata-rata area."""
    height, width = image.shape
    y_edges = np.linspace(0, height, new_height + 1)
    x_edges = np.linspace(0, width, new_width + 1)
    output = np.zeros((new_height, new_width), dtype=np.float32)

    for row in range(new_height):
        y_start = int(np.floor(y_edges[row]))
        y_end = max(int(np.ceil(y_edges[row + 1])), y_start + 1)
        for col in range(new_width):
            x_start = int(np.floor(x_edges[col]))
            x_end = max(int(np.ceil(x_edges[col + 1])), x_start + 1)
            block = image[y_start:y_end, x_start:x_end]
            output[row, col] = float(block.mean()) if block.size else 0.0

    return output


def canvas_to_mnist(canvas_image: np.ndarray) -> np.ndarray:
    """Mengubah gambar canvas menjadi fitur 784 angka bergaya MNIST.

    Langkah ini meniru normalisasi MNIST agar cocok dengan data latih:
    1. Potong ke kotak pembatas (bounding box) angka.
    2. Skalakan sisi terpanjang menjadi 20 px (mempertahankan rasio).
    3. Tempatkan di tengah kanvas 28x28.
    4. Beri sedikit blur lalu pusatkan berdasarkan titik berat (center of mass).
    """
    if canvas_image.max() <= 0:
        return np.zeros((1, N_FEATURES), dtype=np.float32)

    level = 0.2 * float(canvas_image.max())
    y_points, x_points = np.where(canvas_image > level)
    if y_points.size == 0:
        return np.zeros((1, N_FEATURES), dtype=np.float32)

    top, bottom = y_points.min(), y_points.max() + 1
    left, right = x_points.min(), x_points.max() + 1
    cropped = canvas_image[top:bottom, left:right]

    height, width = cropped.shape
    scale = 20.0 / max(height, width)
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    small = _area_resize(cropped, new_height, new_width)

    grid = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    y_offset = (INPUT_SIZE - new_height) // 2
    x_offset = (INPUT_SIZE - new_width) // 2
    grid[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = small

    grid = gaussian_filter(grid, sigma=0.6)

    if grid.sum() > 0:
        center_y, center_x = center_of_mass(grid)
        target = (INPUT_SIZE - 1) / 2.0
        grid = shift(grid, (target - center_y, target - center_x), order=1)

    grid = np.clip(grid, 0, None)
    if grid.max() > 0:
        grid = grid / grid.max()

    return grid.reshape(1, -1).astype(np.float32)


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
class DigitRecognitionApp:
    def __init__(self, root: tk.Tk, model_info: ModelInfo):
        self.root = root
        self.model_info = model_info
        self.canvas_size = 280
        self.brush_size = 22
        self.image = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
        self.last_x: int | None = None
        self.last_y: int | None = None

        self.prediction_var = tk.StringVar(value="-")
        self.confidence_var = tk.StringVar(value="Confidence: -")
        self.top3_var = tk.StringVar(value="Top 3: -")
        self.accuracy_var = tk.StringVar(value=self._accuracy_text())

        self._build_ui()
        self._bind_events()

    def _build_ui(self) -> None:
        self.root.title("AI Digit Recognition")
        self.root.geometry("640x380")
        self.root.minsize(620, 360)

        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Prediction.TLabel", font=("Segoe UI", 56, "bold"))
        style.configure("Action.TButton", font=("Segoe UI", 10))

        main = ttk.Frame(self.root, padding=18)
        main.pack(fill=tk.BOTH, expand=True)
        main.columnconfigure(0, weight=0)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        canvas_frame = ttk.Frame(main)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 18))

        ttk.Label(canvas_frame, text="Gambar angka", style="Title.TLabel").pack(
            anchor="w", pady=(0, 10)
        )
        self.canvas = tk.Canvas(
            canvas_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            highlightthickness=1,
            highlightbackground="#999999",
            cursor="crosshair",
        )
        self.canvas.pack()

        panel = ttk.Frame(main)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)

        ttk.Label(panel, text="Prediksi", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            panel,
            textvariable=self.prediction_var,
            style="Prediction.TLabel",
            anchor="center",
        ).grid(row=1, column=0, sticky="ew", pady=(14, 4))

        ttk.Label(panel, textvariable=self.confidence_var).grid(
            row=2, column=0, sticky="ew", pady=(0, 6)
        )
        ttk.Label(panel, textvariable=self.top3_var).grid(
            row=3, column=0, sticky="ew", pady=(0, 18)
        )
        ttk.Label(panel, textvariable=self.accuracy_var).grid(
            row=4, column=0, sticky="ew", pady=(0, 20)
        )

        button_frame = ttk.Frame(panel)
        button_frame.grid(row=5, column=0, sticky="ew")
        button_frame.columnconfigure((0, 1), weight=1)

        ttk.Button(
            button_frame,
            text="Prediksi",
            style="Action.TButton",
            command=self.predict,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        ttk.Button(
            button_frame,
            text="Bersihkan",
            style="Action.TButton",
            command=self.clear_canvas,
        ).grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))
        ttk.Button(
            button_frame,
            text="Latih ulang",
            style="Action.TButton",
            command=self.retrain_model,
        ).grid(row=1, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(
            button_frame,
            text="Keluar",
            style="Action.TButton",
            command=self.root.destroy,
        ).grid(row=1, column=1, sticky="ew", padx=(6, 0))

        panel.rowconfigure(6, weight=1)

    def _bind_events(self) -> None:
        self.canvas.bind("<ButtonPress-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)

    def _accuracy_text(self) -> str:
        return f"Akurasi model: {self.model_info.accuracy:.2%}"

    def start_draw(self, event: tk.Event) -> None:
        self.last_x = int(np.clip(event.x, 0, self.canvas_size - 1))
        self.last_y = int(np.clip(event.y, 0, self.canvas_size - 1))
        self._paint_at(self.last_x, self.last_y)

    def draw(self, event: tk.Event) -> None:
        x = int(np.clip(event.x, 0, self.canvas_size - 1))
        y = int(np.clip(event.y, 0, self.canvas_size - 1))

        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x,
                self.last_y,
                x,
                y,
                width=self.brush_size,
                fill="white",
                capstyle=tk.ROUND,
                smooth=True,
            )
            self._paint_line(self.last_x, self.last_y, x, y)

        self.last_x = x
        self.last_y = y

    def end_draw(self, _event: tk.Event) -> None:
        self.last_x = None
        self.last_y = None

    def _paint_at(self, x: int, y: int) -> None:
        radius = self.brush_size // 2
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            fill="white",
            outline="white",
        )
        self._paint_circle(x, y, radius)

    def _paint_line(self, x1: int, y1: int, x2: int, y2: int) -> None:
        distance = max(abs(x2 - x1), abs(y2 - y1), 1)
        radius = self.brush_size // 2

        for step in range(distance + 1):
            amount = step / distance
            x = int(round(x1 + (x2 - x1) * amount))
            y = int(round(y1 + (y2 - y1) * amount))
            self._paint_circle(x, y, radius)

    def _paint_circle(self, center_x: int, center_y: int, radius: int) -> None:
        x_min = max(center_x - radius, 0)
        x_max = min(center_x + radius + 1, self.canvas_size)
        y_min = max(center_y - radius, 0)
        y_max = min(center_y + radius + 1, self.canvas_size)

        y_grid, x_grid = np.ogrid[y_min:y_max, x_min:x_max]
        distance = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)
        mask = distance <= radius
        softness = np.clip(1 - (distance / max(radius, 1)), 0.35, 1.0)
        patch = self.image[y_min:y_max, x_min:x_max]
        patch[mask] = np.maximum(patch[mask], 255 * softness[mask])

    def predict(self) -> None:
        if self.image.max() <= 0:
            messagebox.showwarning("Canvas kosong", "Gambar angka terlebih dahulu.")
            return

        features = canvas_to_mnist(self.image)
        probabilities = self.model_info.model.predict_proba(features)[0]
        prediction = int(np.argmax(probabilities))
        confidence = float(probabilities[prediction])
        top3_indices = np.argsort(probabilities)[-3:][::-1]
        top3_text = ", ".join(
            f"{int(index)} ({probabilities[index]:.1%})" for index in top3_indices
        )

        self.prediction_var.set(str(prediction))
        self.confidence_var.set(f"Confidence: {confidence:.1%}")
        self.top3_var.set(f"Top 3: {top3_text}")

    def clear_canvas(self) -> None:
        self.canvas.delete("all")
        self.image.fill(0)
        self.prediction_var.set("-")
        self.confidence_var.set("Confidence: -")
        self.top3_var.set("Top 3: -")

    def retrain_model(self) -> None:
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            self.model_info = train_model(MODEL_PATH)
            self.accuracy_var.set(self._accuracy_text())
            messagebox.showinfo("Selesai", "Model berhasil dilatih ulang.")
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Gagal", f"Model gagal dilatih: {error}")
        finally:
            self.root.config(cursor="")


def run_gui(force_train: bool = False) -> None:
    try:
        model_info = load_or_train_model(force_train=force_train)
    except Exception as error:  # noqa: BLE001
        print(f"Gagal memuat atau melatih model: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    root = tk.Tk()
    DigitRecognitionApp(root, model_info)
    root.mainloop()


def print_training_result(model_info: ModelInfo) -> None:
    print("Model selesai dilatih.")
    print(f"Disimpan di : {MODEL_PATH}")
    print(f"Waktu latih : {model_info.trained_at}")
    print(f"Akurasi     : {model_info.accuracy:.2%}")


def print_evaluation(model_info: ModelInfo) -> None:
    print(f"Model       : {MODEL_PATH}")
    print(f"Waktu latih : {model_info.trained_at}")
    print(f"Akurasi     : {model_info.accuracy:.2%}")
    print()
    print(model_info.report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Digit Recognition 0-9")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Latih model dan simpan ke digit_model.joblib tanpa membuka GUI.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Tampilkan akurasi dan classification report model.",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Latih ulang model sebelum membuka GUI.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.train:
        model_info = train_model(MODEL_PATH)
        print_training_result(model_info)
        return

    if args.evaluate:
        model_info = load_or_train_model(force_train=False)
        print_evaluation(model_info)
        return

    run_gui(force_train=args.force_train)


if __name__ == "__main__":
    main()
