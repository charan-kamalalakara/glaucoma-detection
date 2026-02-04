import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from cnn_model import build_cnn_model


# -------------------------------
# Configuration
# -------------------------------

IMG_SIZE = 128
DATASET_PATH = "dataset/train"
CATEGORIES = ["healthy", "glaucoma"]
EPOCHS = 10
BATCH_SIZE = 16


# -------------------------------
# Load & preprocess images
# -------------------------------

def load_grayscale_data():
    data = []
    labels = []

    for label, category in enumerate(CATEGORIES):
        category_path = os.path.join(DATASET_PATH, category)

        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)

            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0  # normalize

                data.append(img)
                labels.append(label)

            except Exception as e:
                print("Error processing:", img_path, e)

    data = np.array(data).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    labels = np.array(labels)

    return data, labels


# -------------------------------
# Main Training Pipeline
# -------------------------------

if __name__ == "__main__":

    print("Loading grayscale fundus images...")
    X, y = load_grayscale_data()

    print("Data shape :", X.shape)
    print("Labels shape:", y.shape)

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Train samples:", X_train.shape[0])
    print("Validation samples:", X_val.shape[0])

    # -------------------------------
    # Build CNN Model
    # -------------------------------

    model = build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 1))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # -------------------------------
    # Train CNN
    # -------------------------------

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val)
    )

    # -------------------------------
    # Save Model
    # -------------------------------

    model.save("cnn/glaucoma_cnn_model.h5")
    print("CNN model saved as cnn/glaucoma_cnn_model.h5")
