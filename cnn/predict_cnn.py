import sys
import os

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

import cv2
import numpy as np
import tensorflow as tf


from cdr.disc_cup_segmentation import (
    load_image,
    detect_optic_disc,
    detect_optic_cup,
    calculate_cdr,
    diagnose_glaucoma
)

# -------------------------------
# Load trained CNN model
# -------------------------------

model = tf.keras.models.load_model(
    "cnn/glaucoma_cnn_model.h5"
)

IMG_SIZE = 128


# -------------------------------
# Predict using CNN
# -------------------------------

def cnn_predict(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    prob = model.predict(img)[0][0]
    prediction = "GLAUCOMA" if prob >= 0.5 else "HEALTHY"

    return prob, prediction


# -------------------------------
# Hybrid Prediction
# -------------------------------

def hybrid_predict(image_path):
    # --- CDR pipeline ---
    image_rgb, gray = load_image(image_path)

    disc_center, disc_radius, disc_image = detect_optic_disc(
        gray, image_rgb
    )

    cup_radius, cup_image = detect_optic_cup(
        gray, disc_center, disc_radius, disc_image
    )

    cdr = calculate_cdr(cup_radius, disc_radius)
    cdr_diagnosis = diagnose_glaucoma(cdr)

    # --- CNN pipeline ---
    cnn_prob, cnn_diagnosis = cnn_predict(image_path)

    # --- Final decision ---
    if cdr_diagnosis == "GLAUCOMA" or cnn_diagnosis == "GLAUCOMA":
        final_diagnosis = "GLAUCOMA"
    else:
        final_diagnosis = "HEALTHY"

    return {
        "cdr": cdr,
        "cdr_result": cdr_diagnosis,
        "cnn_probability": round(cnn_prob, 3),
        "cnn_result": cnn_diagnosis,
        "final_result": final_diagnosis
    }


# -------------------------------
# Test on one image
# -------------------------------

if __name__ == "__main__":
    IMAGE_PATH = "dataset/test/glaucoma"  # change if needed
    img_name = os.listdir(IMAGE_PATH)[0]
    img_path = f"{IMAGE_PATH}/{img_name}"

    result = hybrid_predict(img_path)

    print("\n===== HYBRID GLAUCOMA PREDICTION =====")
    print("CDR Value        :", result["cdr"])
    print("CDR Diagnosis    :", result["cdr_result"])
    print("CNN Probability  :", result["cnn_probability"])
    print("CNN Diagnosis    :", result["cnn_result"])
    print("FINAL RESULT     :", result["final_result"])
