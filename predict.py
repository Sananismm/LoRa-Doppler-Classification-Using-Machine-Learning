from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "lora_doppler_cnn.keras"

# Change this to the image you want to test
TEST_IMAGE = PROJECT_DIR / "spectrogram_dataset" / "no_doppler" / "frame_732.png"


# ============================================================
# Settings
# ============================================================

IMG_SIZE = (128, 128)

CLASS_NAMES = [
    "moving_away",
    "moving_towards",
    "no_doppler"
]

# IMPORTANT:
# Use the same class order printed during training.
# If your train_model.py printed a different order, change CLASS_NAMES above.


# ============================================================
# Prediction
# ============================================================

def predict_image(image_path):
    model = tf.keras.models.load_model(MODEL_PATH)

    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)

    # Add batch dimension: (128,128,3) -> (1,128,128,3)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)

    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index]

    predicted_class = CLASS_NAMES[predicted_index]

    print("\nPrediction Result")
    print("=================")
    print(f"Image: {image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence * 100:.2f}%")

    print("\nAll class probabilities:")
    for class_name, prob in zip(CLASS_NAMES, predictions[0]):
        print(f"{class_name}: {prob * 100:.2f}%")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TEST_IMAGE.exists():
        raise FileNotFoundError(f"Test image not found: {TEST_IMAGE}")

    predict_image(TEST_IMAGE)


if __name__ == "__main__":
    main()