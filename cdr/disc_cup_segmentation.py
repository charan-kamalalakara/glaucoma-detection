import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# -------------------------------
# Load Image
# -------------------------------
def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Image not found")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image_rgb, gray


# -------------------------------
# Detect Optic Disc
# -------------------------------
def detect_optic_disc(gray, image_rgb):
    blur = cv2.GaussianBlur(gray, (9, 9), 0)

    _, thresh = cv2.threshold(
        blur, 200, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None, None

    disc_contour = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(disc_contour)

    center = (int(x), int(y))
    radius = int(radius)

    disc_image = image_rgb.copy()
    cv2.circle(disc_image, center, radius, (0, 255, 0), 2)

    return center, radius, disc_image


# -------------------------------
# Detect Optic Cup
# -------------------------------
def detect_optic_cup(gray, disc_center, disc_radius, disc_image):
    mask = np.zeros_like(gray)
    cv2.circle(mask, disc_center, disc_radius, 255, -1)

    disc_region = cv2.bitwise_and(gray, gray, mask=mask)
    disc_region_blur = cv2.GaussianBlur(disc_region, (7, 7), 0)

    _, cup_thresh = cv2.threshold(
        disc_region_blur, 220, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        cup_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return 0, disc_image

    cup_contour = max(contours, key=cv2.contourArea)
    (x, y), cup_radius = cv2.minEnclosingCircle(cup_contour)

    cup_center = (int(x), int(y))
    cup_radius = int(cup_radius)

    cup_image = disc_image.copy()
    cv2.circle(cup_image, cup_center, cup_radius, (255, 0, 0), 2)

    return cup_radius, cup_image


# -------------------------------
# Calculate CDR
# -------------------------------
def calculate_cdr(cup_radius, disc_radius):
    if disc_radius == 0:
        return None
    return round(cup_radius / disc_radius, 3)


# -------------------------------
# Diagnosis based on CDR
# -------------------------------
def diagnose_glaucoma(cdr, threshold=0.5):
    if cdr is None:
        return "UNKNOWN"
    return "GLAUCOMA" if cdr >= threshold else "HEALTHY"


# -------------------------------
# Main Pipeline (Test on One Image)
# -------------------------------
def main():
    IMAGE_DIR = "dataset/train/glaucoma"
    image_name = os.listdir(IMAGE_DIR)[0]
    image_path = os.path.join(IMAGE_DIR, image_name)

    print("Processing image:", image_path)

    image_rgb, gray = load_image(image_path)

    disc_center, disc_radius, disc_image = detect_optic_disc(
        gray, image_rgb
    )

    if disc_radius is None:
        print("Optic disc not detected")
        return

    cup_radius, cup_image = detect_optic_cup(
        gray, disc_center, disc_radius, disc_image
    )

    cdr = calculate_cdr(cup_radius, disc_radius)
    diagnosis = diagnose_glaucoma(cdr)

    print(f"Optic Disc Radius: {disc_radius}")
    print(f"Optic Cup Radius : {cup_radius}")
    print(f"CDR              : {cdr}")
    print(f"Diagnosis        : {diagnosis}")

    cv2.putText(
        cup_image,
        f"CDR: {cdr} | {diagnosis}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0) if diagnosis == "GLAUCOMA" else (0, 255, 0),
        2
    )

    plt.figure(figsize=(6, 6))
    plt.imshow(cup_image)
    plt.axis("off")
    plt.title("CDR-based Glaucoma Detection")
    plt.show()


if __name__ == "__main__":
    main()
