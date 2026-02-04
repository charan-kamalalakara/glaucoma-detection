import os
from disc_cup_segmentation import (
    load_image,
    detect_optic_disc,
    detect_optic_cup,
    calculate_cdr,
    diagnose_glaucoma
)

# -------------------------------
# Batch CDR Analysis
# -------------------------------

DATASET_PATH = "dataset/test"   # test folder
CLASSES = ["healthy", "glaucoma"]

results = []

for class_name in CLASSES:
    class_path = os.path.join(DATASET_PATH, class_name)

    print(f"\nProcessing class: {class_name.upper()}")

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)

        try:
            image_rgb, gray = load_image(img_path)

            disc_center, disc_radius, disc_image = detect_optic_disc(
                gray, image_rgb
            )

            if disc_radius is None:
                print(f"{img_name}: Disc not detected")
                continue

            cup_radius, _ = detect_optic_cup(
                gray, disc_center, disc_radius, disc_image
            )

            cdr = calculate_cdr(cup_radius, disc_radius)
            prediction = diagnose_glaucoma(cdr)

            results.append({
                "image": img_name,
                "actual": class_name.upper(),
                "predicted": prediction,
                "cdr": cdr
            })

            print(
                f"{img_name} | Actual: {class_name.upper()} | "
                f"Predicted: {prediction} | CDR: {cdr}"
            )

        except Exception as e:
            print(f"Error processing {img_name}: {e}")

# -------------------------------
# Summary
# -------------------------------

print("\n===== SUMMARY =====")
for r in results[:10]:
    print(r)

print(f"\nTotal images processed: {len(results)}")
