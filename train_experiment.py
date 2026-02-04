# ===============================
# STEP 1: Imports
# ===============================

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2


# ===============================
# STEP 2: Configuration
# ===============================

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 8   # fine-tuning epochs

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"


# ===============================
# STEP 3: Data Generators
# ===============================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest"
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False   # 🔴 CRITICAL
)

validation_steps = test_generator.samples // BATCH_SIZE

print("Class indices:", train_generator.class_indices)


# ===============================
# STEP 4: Load MobileNetV2 Base
# ===============================

base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Initially freeze all layers
base_model.trainable = False

print("MobileNetV2 base model loaded")


# ===============================
# STEP 5: Add Custom Classification Head
# ===============================

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(1, activation="sigmoid")(x)

model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=output
)

model.summary()


# ===============================
# STEP 6: Fine-Tuning Setup
# ===============================

# Unfreeze top layers of MobileNetV2
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

print("Top 30 layers of MobileNetV2 unfrozen for fine-tuning")


# ===============================
# STEP 7: Compile Model (AFTER unfreezing)
# ===============================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("MobileNetV2 model compiled successfully")


# ===============================
# STEP 8: Train the Model
# ===============================

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
    validation_steps=validation_steps
)


# ===============================
# STEP 9: Validation Check
# ===============================

print("Validation class distribution:")
print(np.bincount(test_generator.classes))
