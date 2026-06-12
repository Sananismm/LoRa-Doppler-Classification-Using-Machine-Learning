from pathlib import Path
import numpy as np
import h5py
import matplotlib.pyplot as plt

# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
H5_FILE = PROJECT_DIR / "Dataset_Original.h5"
DATASET_DIR = PROJECT_DIR / "dataset"


# ============================================================
# Signal settings
# ============================================================

FS_HZ = 1_000_000  # sample rate
FC_HZ = 862.5e6  # LoRa carrier frequency
C = 299_792_458.0  # speed of light

# Number of frames to use from H5 file
NUM_FRAMES = 1000

# Velocity for Doppler simulation
VELOCITY_KMH = 36.0

# Use a scale factor to make Doppler visually stronger
# Use 1 for real Doppler, 100 or 1000 for easier visible ML demo
DOPPLER_SCALE = 5000


# ============================================================
# Helper functions
# ============================================================


def kmh_to_mps(velocity_kmh):
    return velocity_kmh * 1000.0 / 3600.0


def calculate_doppler(velocity_mps, fc_hz):
    return (velocity_mps / C) * fc_hz


def apply_doppler(iq, fs_hz, fd_hz):
    n = np.arange(len(iq), dtype=np.float64)
    rotator = np.exp(1j * 2 * np.pi * fd_hz * n / fs_hz)
    return iq * rotator


def clean_iq(iq):
    iq = np.asarray(iq, dtype=np.complex64)

    # Remove invalid values
    mask = np.isfinite(np.real(iq)) & np.isfinite(np.imag(iq))
    iq = iq[mask]

    # Remove DC offset
    iq = iq - np.mean(iq)

    # Normalize RMS power
    rms = np.sqrt(np.mean(np.abs(iq) ** 2))
    if rms > 0:
        iq = iq / rms

    return iq


def row_to_iq(row):
    """
    Convert one H5 row into complex IQ.
    Expected format:
    I0, Q0, I1, Q1, I2, Q2, ...
    """

    row = np.asarray(row).reshape(-1)

    if len(row) % 2 != 0:
        row = row[:-1]

    I = row[0::2].astype(np.float32)
    Q = row[1::2].astype(np.float32)

    iq = I + 1j * Q
    return iq.astype(np.complex64)


def save_constellation_image(iq, output_path):
    """
    Save constellation image without extra labels or axes.
    This makes it better for CNN training.
    """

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


# ============================================================
# Main dataset generation
# ============================================================


def main():
    print("Starting dataset generation...")

    if not H5_FILE.exists():
        raise FileNotFoundError(f"H5 file not found: {H5_FILE}")

    velocity_mps = kmh_to_mps(VELOCITY_KMH)
    physical_fd = calculate_doppler(velocity_mps, FC_HZ)
    applied_fd = physical_fd * DOPPLER_SCALE

    print(f"Velocity: {VELOCITY_KMH} km/h")
    print(f"Physical Doppler: {physical_fd:.2f} Hz")
    print(f"Applied Doppler after scale: {applied_fd:.2f} Hz")

    with h5py.File(H5_FILE, "r") as f:
        if "data" not in f:
            raise RuntimeError("Expected dataset named /data inside H5 file.")

        data = f["data"]
        total_frames = data.shape[0]

        frames_to_use = min(NUM_FRAMES, total_frames)

        print(f"Total frames in H5: {total_frames}")
        print(f"Frames used: {frames_to_use}")

        for frame_index in range(frames_to_use):
            row = data[frame_index, :]
            iq_raw = row_to_iq(row)
            iq_clean = clean_iq(iq_raw)

            # Class 0: no Doppler
            iq_no = iq_clean

            # Class 1: moving towards = positive Doppler
            iq_towards = apply_doppler(iq_clean, FS_HZ, +applied_fd)

            # Class 2: moving away = negative Doppler
            iq_away = apply_doppler(iq_clean, FS_HZ, -applied_fd)

            save_constellation_image(
                iq_no, DATASET_DIR / "no_doppler" / f"frame_{frame_index}.png"
            )

            save_constellation_image(
                iq_towards, DATASET_DIR / "moving_towards" / f"frame_{frame_index}.png"
            )

            save_constellation_image(
                iq_away, DATASET_DIR / "moving_away" / f"frame_{frame_index}.png"
            )

            if frame_index % 50 == 0:
                print(f"Processed frame {frame_index}/{frames_to_use}")

    print("Dataset generation complete.")
    print(f"Images saved in: {DATASET_DIR}")


if __name__ == "__main__":
    main()
