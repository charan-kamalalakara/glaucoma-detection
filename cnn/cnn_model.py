import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)


# -------------------------------
# Build CNN Model
# -------------------------------

def build_cnn_model(input_shape=(128, 128, 1)):
    model = Sequential()

    # --- Convolution Block 1 ---
    model.add(
        Conv2D(
            32, (3, 3),
            activation="relu",
            input_shape=input_shape
        )
    )
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # --- Convolution Block 2 ---
    model.add(
        Conv2D(
            64, (3, 3),
            activation="relu"
        )
    )
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # --- Convolution Block 3 ---
    model.add(
        Conv2D(
            128, (3, 3),
            activation="relu"
        )
    )
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # --- Fully Connected Layers ---
    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.5))

    # --- Output Layer ---
    model.add(Dense(1, activation="sigmoid"))

    return model


# -------------------------------
# Test Model Creation
# -------------------------------
if __name__ == "__main__":
    cnn_model = build_cnn_model()
    cnn_model.summary()
