"""Streamlit app for Cats vs Dogs classifier trained by train.py."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "cats_dogs_model.keras"
METRICS_PATH = ROOT / "results" / "metrics.json"
IMAGE_SIZE = (160, 160)

st.set_page_config(page_title="Кот или собака?", page_icon="🐾", layout="centered")
st.title("🐾 Распознавание котов и собак")
st.write("Загрузите фотографию — нейросеть MobileNetV2 определит, изображена на ней кошка или собака.")

if not MODEL_PATH.exists():
    st.error("Не найден файл cats_dogs_model.keras. Сначала выполните: python train.py")
    st.stop()

@st.cache_resource(show_spinner="Загружаем обученную модель…")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

try:
    model = load_model()
except Exception as error:
    st.error(f"Не удалось загрузить модель: {error}")
    st.stop()

uploaded = st.file_uploader("Выберите изображение", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Не удалось прочитать изображение. Попробуйте другой файл JPG, PNG или WEBP.")
        st.stop()

    st.image(image, caption="Загруженная фотография", use_container_width=True)

    # train.py uses 160×160 inputs; MobileNetV2 preprocessing is INSIDE the saved model.
    resized = image.resize(IMAGE_SIZE)
    batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    with st.spinner("Распознаём изображение…"):
        dog_probability = float(model.predict(batch, verbose=0)[0][0])
    dog_probability = min(1.0, max(0.0, dog_probability))
    cat_probability = 1.0 - dog_probability
    is_dog = dog_probability >= 0.5
    name = "Собака 🐶" if is_dog else "Кошка 🐱"
    confidence = dog_probability if is_dog else cat_probability

    st.success(f"Результат: **{name}**")
    st.metric("Оценка уверенности модели", f"{confidence * 100:.1f}%")
    st.write("Вероятности по оценке модели:")
    st.write(f"🐱 Кошка — {cat_probability * 100:.1f}%")
    st.progress(cat_probability)
    st.write(f"🐶 Собака — {dog_probability * 100:.1f}%")
    st.progress(dog_probability)
    st.caption("Модель обучена различать только котов и собак. Для других объектов результат ненадёжен; проценты не гарантируют правильность ответа.")

if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        with st.expander("Качество модели на тестовой выборке"):
            st.write(f"**Точность:** {metrics['test_accuracy'] * 100:.2f}%")
            st.write(f"**Потери:** {metrics['test_loss']:.4f}")
            for filename, label in [("accuracy.png", "График точности"), ("loss.png", "График потерь")]:
                path = ROOT / "results" / filename
                if path.exists():
                    st.image(str(path), caption=label, use_container_width=True)
    except (ValueError, KeyError, OSError):
        pass
