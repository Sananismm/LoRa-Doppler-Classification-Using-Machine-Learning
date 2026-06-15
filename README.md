# LoRa Doppler Classification Using Machine Learning

This project implements a complete machine learning pipeline for classifying Doppler-affected LoRa signal frames. The system uses IQ samples stored in an H5 dataset, applies simulated Doppler shifts, converts the signal into visual representations, and trains a CNN classifier to identify the Doppler condition.

To download the dataset:
https://drive.google.com/file/d/19XJ2MhmbzOngtk04QxbJxPz4i-spFkL8/view?usp=sharing

## Project Objective

The main objective is to classify LoRa signal samples into different Doppler/motion categories using machine learning.

The final classification classes are:

```text
moving_away
moving_towards
no_doppler
```

The project was first tested using constellation images, but the validation accuracy was low. The representation was then improved by using spectrogram images, which produced significantly better results.

## Dataset Format

The input dataset is an H5 file:

```text
Dataset_Original.h5
```

The expected structure inside the H5 file is:

```text
/data shape = (number_of_frames, 16384)
```

Each row contains interleaved I/Q samples:

```text
I0, Q0, I1, Q1, I2, Q2, ...
```

Each row is converted into complex IQ form:

```python
I = row[0::2]
Q = row[1::2]
iq = I + 1j * Q
```

Since each row has 16384 float values, it becomes:

```text
8192 complex IQ samples per frame
```

## Doppler Model

Doppler shift is calculated using:

```text
fd = (v / c) * fc
```

Where:

| Symbol | Meaning |
|---|---|
| fd | Doppler frequency shift |
| v | Relative velocity between transmitter and receiver |
| c | Speed of light |
| fc | Carrier frequency |

In Python:

```python
def calculate_doppler(velocity_mps, fc_hz):
    c = 299_792_458.0
    return (velocity_mps / c) * fc_hz
```

The Doppler shift is applied by rotating the phase of the IQ signal:

```python
def apply_doppler(iq, fs_hz, fd_hz):
    n = np.arange(len(iq), dtype=np.float64)
    rotator = np.exp(1j * 2 * np.pi * fd_hz * n / fs_hz)
    return iq * rotator
```

Positive Doppler represents movement towards the receiver, while negative Doppler represents movement away from the receiver.

## Project Pipeline

```text
H5 LoRa IQ Dataset
        ↓
Load IQ Frame
        ↓
Convert Interleaved I/Q to Complex IQ
        ↓
Clean Signal
- Remove DC offset
- Normalize RMS magnitude
        ↓
Apply Doppler Simulation
- no_doppler
- moving_towards
- moving_away
        ↓
Generate Image Dataset
- constellation images
- spectrogram images
        ↓
Train CNN Classifier
        ↓
Evaluate Accuracy
        ↓
Save Model
        ↓
Predict New Signal Class
```

## Folder Structure

```text
LoRa_ML_Project/
│
├── Dataset_Original.h5
├── generate_dataset.py
├── generate_spectrogram_dataset.py
├── train_model.py
├── predict.py
│
├── dataset/
│   ├── moving_away/
│   ├── moving_towards/
│   └── no_doppler/
│
├── spectrogram_dataset/
│   ├── moving_away/
│   ├── moving_towards/
│   └── no_doppler/
│
└── models/
    └── lora_doppler_cnn.keras
```

## Required Libraries

Install the required dependencies using:

```bash
pip install numpy pandas matplotlib h5py scikit-learn tensorflow pillow
```

If TensorFlow gives installation issues, use:

```bash
pip install tensorflow-cpu
```

## Step 1: Generate Constellation Dataset

The first approach used constellation images generated from IQ samples.

Main code logic:

```python
def save_constellation_image(iq, output_path):
    n = min(8192, len(iq))
    iq = iq[:n]

    plt.figure(figsize=(4, 4))
    plt.scatter(np.real(iq), np.imag(iq), s=1)
    plt.axis("equal")
    plt.axis("off")
    plt.tight_layout(pad=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()
```

The generated dataset was organized into:

```text
dataset/
├── moving_away/
├── moving_towards/
└── no_doppler/
```

### Result from Constellation Dataset

The CNN trained on constellation images achieved:

```text
Final validation accuracy: 65.33%
```

This showed that constellation images were not sufficiently separable for Doppler classification.

## Step 2: Generate Spectrogram Dataset

Since Doppler mainly affects frequency and phase, spectrogram images were used instead of constellation images.

Main spectrogram generation code:

```python
def save_spectrogram_image(iq, output_path, fs_hz):
    nfft = 512
    hop = 128

    if len(iq) < nfft:
        return

    window = np.hanning(nfft)
    frames = []

    for start in range(0, len(iq) - nfft, hop):
        segment = iq[start:start + nfft] * window
        spec = np.fft.fftshift(np.fft.fft(segment, nfft))
        frames.append(spec)

    S = np.array(frames).T
    S_db = 20 * np.log10(np.abs(S) + 1e-12)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(4, 4))
    plt.imshow(S_db, aspect="auto", origin="lower", cmap="viridis")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()
```

The spectrogram dataset was organized into:

```text
spectrogram_dataset/
├── moving_away/
├── moving_towards/
└── no_doppler/
```

## Step 3: CNN Model Training

The model was trained using TensorFlow/Keras.

Main dataset loading code:

```python
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(128, 128),
    batch_size=32,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(128, 128),
    batch_size=32,
)
```

CNN architecture:

```python
def build_model(num_classes):
    model = models.Sequential([
        layers.Rescaling(1.0 / 255, input_shape=(128, 128, 3)),

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
```

Training command:

```bash
python train_model.py
```

Model output path:

```text
models/lora_doppler_cnn.keras
```

## Step 4: Model Testing and Prediction

After training, the saved model was tested using `predict.py`.

Main prediction code:

```python
model = tf.keras.models.load_model(MODEL_PATH)

img = load_img(image_path, target_size=(128, 128))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

predictions = model.predict(img_array)
predicted_index = np.argmax(predictions[0])
confidence = predictions[0][predicted_index]
predicted_class = CLASS_NAMES[predicted_index]
```

Class names used:

```python
CLASS_NAMES = [
    "moving_away",
    "moving_towards",
    "no_doppler"
]
```

Example prediction result:

```text
Image: spectrogram_dataset/no_doppler/frame_732.png
Predicted class: no_doppler
Confidence: 100.00%

All class probabilities:
moving_away: 0.00%
moving_towards: 0.00%
no_doppler: 100.00%
```

## Final Results

| Dataset Representation | Validation Accuracy |
|---|---:|
| Constellation Images | 65.33% |
| Spectrogram Images | 100.00% |

The spectrogram-based approach performed much better than the constellation-based approach.

## Why Spectrograms Worked Better

Doppler shift mainly affects the phase and frequency of the received signal. A constellation plot shows the I/Q distribution, but for LoRa signals, the constellation does not form clean fixed points like QPSK or QAM. LoRa is chirp-based, so its constellation can appear as a cloud or rotating pattern.

A spectrogram shows how frequency content changes over time. Therefore, it makes Doppler effects much more visible:

```text
moving_towards → positive frequency shift
moving_away    → negative frequency shift
no_doppler     → original frequency pattern
```

This is why the CNN achieved much higher accuracy with spectrogram images.

## Screenshots / Results

Add screenshots from the project into a folder such as:

```text
assets/
```

Then reference them in this README like this:

```markdown
![Spectrogram samples](assets/spectrogram_samples.png)
![Prediction result](assets/prediction_result.png)
![100 percent accuracy](assets/final_accuracy_100.png)
![65 percent accuracy](assets/constellation_accuracy_65.png)
```

Suggested images to include:

1. Spectrogram samples from the three classes
2. Prediction output showing `no_doppler` with 100% confidence
3. Training result showing 100% validation accuracy
4. Previous constellation result showing 65.33% validation accuracy

## Important Note

A Doppler scale factor was used to exaggerate the Doppler effect for the first ML classification experiment. This helped validate the full machine learning pipeline. Future work should test the model with more realistic Doppler values and real-world received LoRa signals.

## Conclusion

This project successfully built an end-to-end ML classification pipeline for Doppler-affected LoRa signals. The first approach used constellation images and achieved 65.33% validation accuracy. After analyzing the limitation, the signal representation was changed to spectrogram images, which better capture Doppler-related frequency shifts. The final CNN model achieved 100% validation accuracy on the generated spectrogram dataset and was able to correctly predict test samples with high confidence.

## How to Run

Generate the spectrogram dataset:

```bash
python generate_spectrogram_dataset.py
```

Train the model:

```bash
python train_model.py
```

Test prediction:

```bash
python predict.py
```

## Future Work

Possible improvements:

- Test with realistic Doppler scale factors
- Add more motion classes with different velocities
- Use raw IQ samples directly with a 1D CNN
- Test on real SDR-captured LoRa data
- Add confusion matrix and classification report
- Compare CNN, 1D-CNN, LSTM, and classical ML models
