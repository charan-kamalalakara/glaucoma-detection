import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import os
import sys

# -------------------------------
# Fix import paths (project root)
# -------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

from cnn.predict_cnn import hybrid_predict


# -------------------------------
# Create main window
# -------------------------------

root = tk.Tk()
root.title("Glaucoma Detection System")
root.geometry("600x700")


# -------------------------------
# Title
# -------------------------------

title_label = Label(
    root,
    text="Glaucoma Detection using CNN + CDR",
    font=("Arial", 16, "bold")
)
title_label.pack(pady=15)


# -------------------------------
# Image display label
# -------------------------------

image_label = Label(root)
image_label.pack(pady=10)


# -------------------------------
# Result labels
# -------------------------------

cdr_label = Label(root, text="", font=("Arial", 12))
cdr_label.pack(pady=5)

cnn_label = Label(root, text="", font=("Arial", 12))
cnn_label.pack(pady=5)

final_label = Label(root, text="", font=("Arial", 14, "bold"))
final_label.pack(pady=10)


# -------------------------------
# Upload & Predict
# -------------------------------

def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    # Display image
    img = Image.open(file_path)
    img = img.resize((300, 300))
    img_tk = ImageTk.PhotoImage(img)

    image_label.configure(image=img_tk)
    image_label.image = img_tk

    # Run hybrid prediction
    result = hybrid_predict(file_path)

    cdr_value = result["cdr"]
    cnn_prob = result["cnn_probability"]
    final_result = result["final_result"]

    # Update result labels
    cdr_label.config(text=f"CDR Value: {cdr_value}")
    cnn_label.config(text=f"CNN Glaucoma Probability: {cnn_prob}")

    if final_result == "GLAUCOMA":
        final_label.config(
            text="FINAL DIAGNOSIS: GLAUCOMA",
            fg="red"
        )
    else:
        final_label.config(
            text="FINAL DIAGNOSIS: HEALTHY",
            fg="green"
        )


# -------------------------------
# Upload button
# -------------------------------

upload_btn = Button(
    root,
    text="Upload Fundus Image",
    command=upload_image,
    font=("Arial", 12),
    bg="#4CAF50",
    fg="white",
    padx=10,
    pady=5
)
upload_btn.pack(pady=15)


# -------------------------------
# Run GUI
# -------------------------------

root.mainloop()
