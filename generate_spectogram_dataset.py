from pathlib import Path
import numpy as np
import h5py
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
H5_FILE = PROJECT_DIR / "Dataset_Original.h5"
DATASET_DIR = PROJECT_DIR / "spectrogram_dataset"


# ============================================================
# Signal settings
# ============================================================

FS_HZ = 1_000_000
FC_HZ = 862.5e6
C = 299_792_458.0

NUM_FRAMES = 1000
VELOCITY_KMH = 36.0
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

    mask = np.isfinite(np.real(iq)) & np.isfinite(np.imag(iq))
    iq = iq[mask]

    iq = iq - np.mean(iq)

    rms = np.sqrt(np.mean(np.abs(iq) ** 2))
    if rms > 0:
        iq = iq / rms

    return iq


def row_to_iq(row):
    row = np.asarray(row).reshape(-1)

    if len(row) % 2 != 0:
        row = row[:-1]

    I = row[0::2].astype(np.float32)
    Q = row[1::2].astype(np.float32)

    return (I + 1j * Q).astype(np.complex64)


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
    plt.imshow(
        S_db,
        aspect="auto",
        origin="lower",
        cmap="viridis"
    )
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("Generating spectrogram dataset...")

    if not H5_FILE.exists():
        raise FileNotFoundError(f"H5 file not found: {H5_FILE}")

    velocity_mps = kmh_to_mps(VELOCITY_KMH)
    physical_fd = calculate_doppler(velocity_mps, FC_HZ)
    applied_fd = physical_fd * DOPPLER_SCALE

    print(f"Velocity: {VELOCITY_KMH} km/h")
    print(f"Physical Doppler: {physical_fd:.2f} Hz")
    print(f"Applied Doppler: {applied_fd:.2f} Hz")

    with h5py.File(H5_FILE, "r") as f:
        if "data" not in f:
            raise RuntimeError("Expected /data inside H5 file.")

        data = f["data"]
        total_frames = data.shape[0]
        frames_to_use = min(NUM_FRAMES, total_frames)

        print(f"Total frames: {total_frames}")
        print(f"Frames used: {frames_to_use}")

        for frame_index in range(frames_to_use):
            row = data[frame_index, :]
            iq_raw = row_to_iq(row)
            iq_clean = clean_iq(iq_raw)

            iq_no = iq_clean
            iq_towards = apply_doppler(iq_clean, FS_HZ, +applied_fd)
            iq_away = apply_doppler(iq_clean, FS_HZ, -applied_fd)

            save_spectrogram_image(
                iq_no,
                DATASET_DIR / "no_doppler" / f"frame_{frame_index}.png",
                FS_HZ
            )

            save_spectrogram_image(
                iq_towards,
                DATASET_DIR / "moving_towards" / f"frame_{frame_index}.png",
                FS_HZ
            )

            save_spectrogram_image(
                iq_away,
                DATASET_DIR / "moving_away" / f"frame_{frame_index}.png",
                FS_HZ
            )

            if frame_index % 50 == 0:
                print(f"Processed frame {frame_index}/{frames_to_use}")

    print("Spectrogram dataset complete.")
    print(f"Saved in: {DATASET_DIR}")


if __name__ == "__main__":
    main()