"""Локальное настольное приложение для Cats & Dogs MobileNetV2.

Запуск из папки CatsDogsML:
    python app_tkinter.py

Требуется обученная модель cats_dogs_model.keras рядом с этим файлом.
Веса основной сети и предварительная обработка уже включены в сохранённую модель.
"""

import json
import os
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image, ImageOps, ImageTk, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "cats_dogs_model.keras"
METRICS_PATH = ROOT / "results" / "metrics.json"
IMAGE_SIZE = (160, 160)

BG = "#0B1220"
PANEL = "#141F32"
PANEL_2 = "#1B2A40"
TEXT = "#F3F7FF"
MUTED = "#A8B8D0"
ACCENT = "#57A6FF"
GREEN = "#56D9A0"
BORDER = "#2A3A52"


class ClassifierApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Cats & Dogs AI — распознавание изображений")
        root.geometry("980x690")
        root.minsize(770, 610)
        root.configure(bg=BG)

        self.events = queue.Queue()
        self.model = None
        self.current_image = None
        self.current_path = None
        self.preview_photo = None
        self.busy = True
        self._build_ui()
        root.after(90, self._process_events)
        self._load_model_in_background()

    def _label(self, parent, text, size=12, color=TEXT, weight="normal", **kwargs):
        return tk.Label(parent, text=text, font=("Segoe UI", size, weight),
                        fg=color, bg=parent.cget("bg"), **kwargs)

    def _build_ui(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=28, pady=(22, 14))
        self._label(top, "🐾  Cats & Dogs AI", 24, TEXT, "bold").pack(anchor="w")
        self._label(top, "Локальное приложение на Tkinter · MobileNetV2 + TensorFlow", 11, MUTED).pack(anchor="w", pady=(3, 0))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=28, pady=(0, 14))
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=4)
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        self._label(left, "ФОТОГРАФИЯ", 11, MUTED, "bold").pack(anchor="w", padx=22, pady=(20, 12))
        self.preview_panel = tk.Frame(left, bg=PANEL_2, height=385)
        self.preview_panel.pack(fill="both", expand=True, padx=22, pady=(0, 16))
        self.preview_panel.pack_propagate(False)
        self.preview_label = tk.Label(self.preview_panel, text="Выберите фотографию\nкошки или собаки", font=("Segoe UI", 16),
                                      fg=MUTED, bg=PANEL_2, justify="center")
        self.preview_label.pack(expand=True, fill="both")
        self.filename_label = self._label(left, "Файл не выбран", 10, MUTED, anchor="w")
        self.filename_label.pack(fill="x", padx=22, pady=(0, 10))
        self.choose_button = tk.Button(left, text="📁  Выбрать фотографию", command=self.choose_file,
                                       font=("Segoe UI", 12, "bold"), fg="#071323", bg=ACCENT,
                                       activeforeground="#071323", activebackground="#80BAFF",
                                       relief="flat", cursor="hand2", padx=16, pady=13, state="disabled")
        self.choose_button.pack(fill="x", padx=22, pady=(0, 22))

        self._label(right, "РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ", 11, MUTED, "bold").pack(anchor="w", padx=22, pady=(20, 14))
        self.result_label = self._label(right, "Ожидание модели…", 21, TEXT, "bold", wraplength=290, justify="left")
        self.result_label.pack(anchor="w", padx=22)
        self.confidence_label = self._label(right, "", 14, GREEN, "bold")
        self.confidence_label.pack(anchor="w", padx=22, pady=(5, 20))
        self._label(right, "КОШКА", 10, MUTED, "bold").pack(anchor="w", padx=22)
        self.cat_bar = self._make_bar(right)
        self.cat_value = self._label(right, "—", 11, TEXT, "bold")
        self.cat_value.pack(anchor="e", padx=22, pady=(4, 18))
        self._label(right, "СОБАКА", 10, MUTED, "bold").pack(anchor="w", padx=22)
        self.dog_bar = self._make_bar(right)
        self.dog_value = self._label(right, "—", 11, TEXT, "bold")
        self.dog_value.pack(anchor="e", padx=22, pady=(4, 18))

        separator = tk.Frame(right, bg=BORDER, height=1)
        separator.pack(fill="x", padx=22, pady=(0, 15))
        self.metrics_label = self._label(right, "", 11, MUTED, justify="left", wraplength=315)
        self.metrics_label.pack(anchor="w", padx=22)
        self._label(right, "Модель знает только два класса. Для других объектов\nрезультат может быть неверным; проценты — оценка модели.",
                    9, MUTED, justify="left", wraplength=315).pack(side="bottom", anchor="w", padx=22, pady=22)

        self.status_var = tk.StringVar(value="Загружаем обученную модель…")
        status = tk.Frame(self.root, bg=BG)
        status.pack(fill="x", padx=28, pady=(0, 16))
        tk.Label(status, textvariable=self.status_var, fg=MUTED, bg=BG,
                 font=("Segoe UI", 10), anchor="w").pack(side="left")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=120)
        self.progress.pack(side="right")
        self.progress.start(12)

    def _make_bar(self, parent):
        canvas = tk.Canvas(parent, width=300, height=14, bg=PANEL_2,
                           highlightthickness=0, bd=0)
        canvas.pack(fill="x", padx=22, pady=(8, 0))
        canvas.value = 0.0
        canvas.bind("<Configure>", lambda _event, c=canvas: self._draw_bar(c))
        return canvas

    def _draw_bar(self, canvas):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)
        canvas.create_rectangle(0, 0, width, height, fill=PANEL_2, outline="")
        canvas.create_rectangle(0, 0, width * canvas.value, height,
                                fill=GREEN if canvas is self.cat_bar else ACCENT, outline="")

    def _set_bar(self, canvas, value):
        canvas.value = max(0.0, min(1.0, float(value)))
        self._draw_bar(canvas)

    def _load_model_in_background(self):
        if not MODEL_PATH.is_file():
            self.status_var.set("Не найден cats_dogs_model.keras — скопируйте модель в папку приложения.")
            self.result_label.config(text="Модель не найдена")
            self.progress.stop()
            self.progress.pack_forget()
            messagebox.showerror("Модель не найдена", f"В папке приложения отсутствует файл:\n{MODEL_PATH}\n\n"
                                 "Скопируйте туда обученную cats_dogs_model.keras и перезапустите приложение.")
            return
        threading.Thread(target=self._model_worker, daemon=True).start()

    def _model_worker(self):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            self.events.put(("model_ready", model))
        except Exception as exc:
            self.events.put(("error", "Не удалось загрузить модель", str(exc)))

    def choose_file(self):
        path = filedialog.askopenfilename(
            title="Выберите фотографию", filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.webp *.bmp"),
                ("Все файлы", "*.*")])
        if not path:
            return
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            messagebox.showerror("Ошибка изображения", f"Не удалось открыть фотографию:\n{exc}")
            return
        self.current_image = image
        self.current_path = Path(path)
        self.filename_label.config(text=self.current_path.name)
        self._show_preview(image)
        self.result_label.config(text="Анализ изображения…")
        self.confidence_label.config(text="")
        self.status_var.set("Нейросеть распознаёт фотографию…")
        self.choose_button.config(state="disabled")
        self.progress.pack(side="right")
        self.progress.start(12)
        threading.Thread(target=self._predict_worker, args=(image.copy(),), daemon=True).start()

    def _show_preview(self, image):
        # Keep proportions; never modify the source image used by prediction.
        preview = image.copy()
        preview.thumbnail((520, 430), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.config(image=self.preview_photo, text="")

    def _predict_worker(self, image):
        try:
            resized = image.resize(IMAGE_SIZE)
            batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
            # The saved Keras model already includes MobileNetV2 preprocessing.
            output = self.model.predict(batch, verbose=0)
            dog_prob = float(output[0][0])
            if not np.isfinite(dog_prob):
                raise ValueError("Модель вернула некорректный результат")
            self.events.put(("prediction", min(1.0, max(0.0, dog_prob))))
        except Exception as exc:
            self.events.put(("error", "Ошибка распознавания", str(exc)))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "model_ready":
                    self.model = event[1]
                    self.result_label.config(text="Загрузите изображение")
                    self.choose_button.config(state="normal")
                    self.status_var.set("Модель загружена. Приложение готово к работе без интернета.")
                    self.progress.stop()
                    self.progress.pack_forget()
                    self._load_metrics()
                elif event[0] == "prediction":
                    dog_prob = event[1]
                    cat_prob = 1.0 - dog_prob
                    is_dog = dog_prob >= 0.5
                    self.result_label.config(text="Собака 🐶" if is_dog else "Кошка 🐱")
                    self.confidence_label.config(text=f"Уверенность: {max(cat_prob, dog_prob)*100:.1f}%")
                    self.cat_value.config(text=f"{cat_prob*100:.1f}%")
                    self.dog_value.config(text=f"{dog_prob*100:.1f}%")
                    self._set_bar(self.cat_bar, cat_prob)
                    self._set_bar(self.dog_bar, dog_prob)
                    self.choose_button.config(state="normal")
                    self.status_var.set("Готово! Вы можете выбрать другую фотографию.")
                    self.progress.stop()
                    self.progress.pack_forget()
                elif event[0] == "error":
                    _, title, details = event
                    self.result_label.config(text="Ошибка")
                    self.choose_button.config(state="normal" if self.model is not None else "disabled")
                    self.status_var.set(title)
                    self.progress.stop()
                    self.progress.pack_forget()
                    messagebox.showerror(title, details)
        except queue.Empty:
            pass
        self.root.after(90, self._process_events)

    def _load_metrics(self):
        try:
            if METRICS_PATH.is_file():
                data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                self.metrics_label.config(text=(
                    "Качество на тестовой выборке\n"
                    f"Точность: {float(data['test_accuracy'])*100:.2f}%  ·  "
                    f"Потери: {float(data['test_loss']):.4f}"))
            else:
                self.metrics_label.config(text="Обученная модель MobileNetV2")
        except (OSError, ValueError, KeyError, TypeError):
            self.metrics_label.config(text="Обученная модель MobileNetV2")


def main():
    root = tk.Tk()
    ClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
