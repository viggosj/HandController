
import pandas as pd
import numpy as np
import tensorflow as tf

tf.keras.utils.set_random_seed(42)

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix


# ---------- Configuration ----------

DATASET_PATH = Path("dataset/landmarks.csv")
MODEL_PATH = Path("models/gesture_classifier.keras")

RANDOM_STATE = 42


# ---------- Load dataset ----------

df = pd.read_csv(DATASET_PATH)

X = df.iloc[:, :63].values.astype(np.float32)
y = df["label"].values.astype(np.int32)

print(f"Dataset shape: {X.shape}")
print(f"Labels shape: {y.shape}")


# ---------- Split dataset ----------

# First separate training data from temporary data.
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Split temporary data into validation and testing.
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)


# ---------- Build model ----------

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(4, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ---------- Train model ----------

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping]
)


# ---------- Evaluate model ----------

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print(f"\nTest accuracy: {test_accuracy:.4f}")
print(f"Test loss: {test_loss:.4f}")

predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification report:")
print(classification_report(y_test, predicted_labels))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, predicted_labels))


# ---------- Save model ----------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
model.save(MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")
