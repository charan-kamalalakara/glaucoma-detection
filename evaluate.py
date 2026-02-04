import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------
# Configuration
# -------------------------------

IMG_SIZE = 128
TEST_DIR = "dataset/test"
CATEGORIES = ["healthy", "glaucoma"]

# -------------------------------
# Load trained CNN model
# -------------------------------

model = tf.keras.models.load_model("cnn/glaucoma_cnn_model.h5")

print("CNN model loaded for evaluation")


# -------------------------------
# Load test data
# -------------------------------

def load_test_data():
    images = []
    labels = []

    for label, category in enumerate(CATEGORIES):
        category_path = os.path.join(TEST_DIR, category)

        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0

            images.append(img)
            labels.append(label)

    images = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    labels = np.array(labels)

    return images, labels


# -------------------------------
# Evaluate CNN
# -------------------------------

if __name__ == "__main__":

    X_test, y_test = load_test_data()

    print("Test samples:", X_test.shape[0])

    # CNN predictions
    probs = model.predict(X_test)
    y_pred = (probs >= 0.5).astype(int).flatten()

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["Healthy", "Glaucoma"]
    )

    print("\n===== CNN EVALUATION RESULTS =====")
    print("Accuracy:", round(acc, 3))
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)
