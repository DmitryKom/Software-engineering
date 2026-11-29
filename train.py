"""Cats vs Dogs — transfer learning with MobileNetV2 (TensorFlow 2 / Keras 3).

Run from the CatsDogsML project root:
    python train.py
"""
from pathlib import Path
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "cats_and_dogs_filtered"
TRAIN = DATA / "train"
VALIDATION = DATA / "validation"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 5


def main():
    tf.keras.utils.set_random_seed(SEED)
    for folder in (TRAIN / "cats", TRAIN / "dogs", VALIDATION / "cats", VALIDATION / "dogs"):
        if not folder.exists():
            raise FileNotFoundError(f"Не найдена папка: {folder}")

    train_ds = keras.utils.image_dataset_from_directory(
        TRAIN, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="binary", shuffle=True, seed=SEED
    )
    # Split the supplied 1000 validation pictures into separate validation and test subsets.
    val_ds = keras.utils.image_dataset_from_directory(
        VALIDATION, validation_split=0.5, subset="training", seed=SEED,
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode="binary"
    )
    test_ds = keras.utils.image_dataset_from_directory(
        VALIDATION, validation_split=0.5, subset="validation", seed=SEED,
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode="binary"
    )
    print("Классы:", train_ds.class_names, "(0 = cats, 1 = dogs)")
    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.08),
        keras.layers.RandomZoom(0.1),
    ], name="augmentation")

    # ImageNet weights are downloaded automatically on the first run.
    base = keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    print("\nНачинаем обучение (5 эпох). На CPU это может занять время.\n")
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    loss, accuracy = model.evaluate(test_ds, verbose=1)
    model_path = ROOT / "cats_dogs_model.keras"
    model.save(model_path)
    print(f"\nТочность на тестовых данных: {accuracy * 100:.2f}%")
    print(f"Потери на тестовых данных: {loss:.4f}")
    print(f"Модель сохранена: {model_path}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["accuracy"], marker="o", label="Обучение")
    ax.plot(history.history["val_accuracy"], marker="o", label="Валидация")
    ax.set(xlabel="Эпоха", ylabel="Точность", title="Точность модели")
    ax.set_xticks(range(EPOCHS), labels=[str(i) for i in range(1, EPOCHS + 1)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["loss"], marker="o", label="Обучение")
    ax.plot(history.history["val_loss"], marker="o", label="Валидация")
    ax.set(xlabel="Эпоха", ylabel="Потери", title="Функция потерь")
    ax.set_xticks(range(EPOCHS), labels=[str(i) for i in range(1, EPOCHS + 1)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "loss.png", dpi=160)
    plt.close(fig)

    metrics = {"model": "MobileNetV2 (ImageNet, frozen base)",
               "image_size": list(IMAGE_SIZE), "epochs": EPOCHS,
               "class_names": class_names, "test_accuracy": float(accuracy),
               "test_loss": float(loss),
               "history": {k: [float(v) for v in values]
                           for k, values in history.history.items()}}
    (OUT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Графики и результаты сохранены в папку results")


if __name__ == "__main__":
    main()
