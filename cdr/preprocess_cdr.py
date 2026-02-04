import cv2
import matplotlib.pyplot as plt
import os

# -------------------------------
# STEP 2: Load a sample image
# -------------------------------

# CHANGE THIS PATH if you want to test another image
IMAGE_PATH = "dataset/train/glaucoma"

# Pick the first image from the folder
image_name = os.listdir(IMAGE_PATH)[0]
image_path = os.path.join(IMAGE_PATH, image_name)

print("Using image:", image_path)

# Read image (BGR format)
image = cv2.imread(image_path)

if image is None:
    raise ValueError("Image not loaded. Check the path.")

# Convert BGR → RGB (for correct display)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# -------------------------------
# STEP 3: Convert to Grayscale
# -------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# -------------------------------
# STEP 4: Display images
# -------------------------------

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("Original Fundus Image")
plt.imshow(image_rgb)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Grayscale Image")
plt.imshow(gray, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()
