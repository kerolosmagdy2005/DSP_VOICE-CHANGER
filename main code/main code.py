import os
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import os

# ============================================================
# CONFIGURATION
# ============================================================

# Check these paths and change them if your folders are different.
INPUT_FILE = r"D:\DSP_VOICE CHANGER\samples\freesound_community-intoxiqatorz-107314.wav"
OUTPUT_FILE = r"D:\DSP_VOICE CHANGER\samples\modified.wav"

N_FFT = 2048
HOP_SIZE = 512
PITCH_FACTOR = .75

#========================
#file load function
#========================
def load_audio_file():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[
            ("WAV Audio Files", "*.wav"),
            ("All Files", "*.*")
        ]
    )

    root.destroy()

    if not file_path:
        print("No audio file selected!")
        return None

    return file_path
# ============================================================
# MANUAL FFT AND IFFT (RADIX-2 COOLEY-TUKEY)
# ============================================================

def fft_manual(signal):
    """Calculate the full complex FFT of a power-of-two length signal."""
    x = np.asarray(signal, dtype=np.complex128).copy()
    n = len(x)

    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FFT length must be a positive power of two.")

    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit

        if i < j:
            x[i], x[j] = x[j], x[i]

    # Butterfly calculations
    size = 2
    while size <= n:
        half = size // 2
        angle = -2.0 * np.pi / size
        w_step = complex(np.cos(angle), np.sin(angle))

        for start in range(0, n, size):
            w = 1.0 + 0.0j

            for k in range(half):
                even = x[start + k]
                odd = w * x[start + k + half]

                x[start + k] = even + odd
                x[start + k + half] = even - odd

                w *= w_step

        size *= 2

    return x


def ifft_manual(spectrum):
    """Calculate the inverse complex FFT using the conjugate property."""
    spectrum = np.asarray(spectrum, dtype=np.complex128)
    n = len(spectrum)

    if n == 0:
        raise ValueError("IFFT input cannot be empty.")

    return np.conjugate(
        fft_manual(np.conjugate(spectrum))
    ) / n


def real_fft_manual(signal):
    """Return the non-negative frequency bins of a real signal."""
    full_spectrum = fft_manual(signal)
    return full_spectrum[:len(signal) // 2 + 1]


def real_ifft_manual(half_spectrum, n):
    """Rebuild a real signal from its one-sided frequency spectrum."""
    half_spectrum = np.asarray(half_spectrum, dtype=np.complex128)

    if n % 2 != 0 or len(half_spectrum) != n // 2 + 1:
        raise ValueError("Invalid one-sided spectrum size.")

    full_spectrum = np.zeros(n, dtype=np.complex128)
    full_spectrum[:n // 2 + 1] = half_spectrum

    # Recreate negative frequencies by conjugate symmetry.
    for k in range(1, n // 2):
        full_spectrum[n - k] = np.conjugate(half_spectrum[k])

    return np.real(ifft_manual(full_spectrum))


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(filename):
    if not os.path.isfile(filename):
        raise FileNotFoundError(
            f"Input file not found:\n{filename}\n"
            "Please correct INPUT_FILE at the top of the program."
        )

    audio, sample_rate = sf.read(filename)

    # Convert stereo/multichannel audio to mono.
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if len(audio) == 0:
        raise ValueError("The audio file is empty.")

    print("Audio loaded successfully")
    print("Sample rate:", sample_rate)
    print("Duration:", len(audio) / sample_rate, "seconds")

    return audio.astype(np.float64), sample_rate


# ============================================================
# CREATE HANN WINDOW
# ============================================================

def create_window(size):
    n = np.arange(size)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / size)


# ============================================================
# STFT
# ============================================================

def stft(signal):
    if len(signal) == 0:
        raise ValueError("Cannot calculate STFT of an empty signal.")

    window = create_window(N_FFT)
    padding = N_FFT // 2

    # Center the original signal by adding zeros at both ends.
    padded_signal = np.pad(signal, (padding, padding))

    # Add trailing zeros if needed to complete the last frame.
    remainder = (len(padded_signal) - N_FFT) % HOP_SIZE
    if remainder != 0:
        padded_signal = np.pad(
            padded_signal, (0, HOP_SIZE - remainder)
        )

    num_frames = 1 + (len(padded_signal) - N_FFT) // HOP_SIZE
    num_bins = N_FFT // 2 + 1

    spectrum = np.zeros(
        (num_bins, num_frames), dtype=np.complex128
    )

    for frame_index in range(num_frames):
        start = frame_index * HOP_SIZE
        frame = padded_signal[start:start + N_FFT]

        # Apply analysis window, then calculate FFT manually.
        frame = frame * window
        spectrum[:, frame_index] = real_fft_manual(frame)

    return spectrum


# ============================================================
# MANUAL PHASE UNWRAPPING
# ============================================================

def unwrap_phase_manual(phase):
    if phase.shape[1] == 0:
        return phase.copy()

    unwrapped = np.zeros_like(phase)
    unwrapped[:, 0] = phase[:, 0]
    two_pi = 2.0 * np.pi

    for k in range(phase.shape[0]):
        for t in range(1, phase.shape[1]):
            difference = phase[k, t] - phase[k, t - 1]

            while difference > np.pi:
                difference -= two_pi

            while difference < -np.pi:
                difference += two_pi

            unwrapped[k, t] = unwrapped[k, t - 1] + difference

    return unwrapped


# ============================================================
# CUSTOM LINEAR INTERPOLATION
# ============================================================

def custom_interpolation(y1, y2, alpha):
    return y1 + alpha * (y2 - y1)


# ============================================================
# PHASE VOCODER
# ============================================================

def phase_vocoder(spectrum, stretch_factor):
    num_bins, num_frames = spectrum.shape

    if num_frames < 2:
        raise ValueError(
            "Audio is too short for phase-vocoder processing. "
            "Please use a longer recording."
        )

    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)

    frequencies = np.arange(num_bins)

    # Expected phase advance for each frequency bin per input hop.
    expected_phase = (
        2.0 * np.pi * frequencies * HOP_SIZE / N_FFT
    )

    frame_indices = np.arange(num_frames)
    expected_progression = (
        expected_phase[:, None] * frame_indices[None, :]
    )

    # Remove the expected phase progression before unwrapping.
    residual_phase = phase - expected_progression
    unwrapped_residual = unwrap_phase_manual(residual_phase)

    # Residual phase changes between consecutive input frames.
    phase_difference = np.diff(unwrapped_residual, axis=1)

    output_frames = (
        int(np.ceil((num_frames - 1) * stretch_factor)) + 1
    )

    output_spectrum = np.zeros(
        (num_bins, output_frames), dtype=np.complex128
    )

    accumulated_phase = phase[:, 0].copy()

    for t in range(output_frames):
        # Corresponding position in the input spectrogram.
        position = min(t / stretch_factor, num_frames - 1)

        index = int(np.floor(position))
        index = min(index, num_frames - 2)

        alpha = position - index
        next_index = index + 1

        # Interpolate magnitude between adjacent input frames.
        current_magnitude = custom_interpolation(
            magnitude[:, index],
            magnitude[:, next_index],
            alpha
        )

        # Interpolate residual phase advance.
        current_difference = custom_interpolation(
            phase_difference[:, index],
            phase_difference[:, next_index]
            if next_index < phase_difference.shape[1]
            else phase_difference[:, index],
            alpha
        )

        # Accumulate the output phase.
        if t > 0:
            accumulated_phase += expected_phase + current_difference

        output_spectrum[:, t] = (
            current_magnitude * np.exp(1j * accumulated_phase)
        )

    return output_spectrum


# ============================================================
# INVERSE STFT
# ============================================================

def istft(spectrum, original_length, stretch_factor):
    window = create_window(N_FFT)
    num_frames = spectrum.shape[1]
    padding = N_FFT // 2

    stretch_length = int(np.ceil(original_length * stretch_factor))
    output_length = (num_frames - 1) * HOP_SIZE + N_FFT

    output = np.zeros(output_length, dtype=np.float64)
    window_sum = np.zeros(output_length, dtype=np.float64)

    for frame_index in range(num_frames):
        start = frame_index * HOP_SIZE

        # Inverse FFT is implemented manually.
        frame = real_ifft_manual(spectrum[:, frame_index], N_FFT)

        # Apply synthesis window and overlap-add.
        frame = frame * window
        output[start:start + N_FFT] += frame
        window_sum[start:start + N_FFT] += window ** 2

    # Normalize overlapping window contributions.
    valid = window_sum > 1e-10
    output[valid] /= window_sum[valid]

    # Remove the initial padding and keep the stretched duration.
    output = output[padding:padding + stretch_length]

    if len(output) < stretch_length:
        output = np.pad(
            output, (0, stretch_length - len(output))
        )

    return output


# ============================================================
# CUSTOM SINC INTERPOLATION / RESAMPLING
# ============================================================

def sinc_manual(x):
    """Calculate sinc(x) = sin(pi*x)/(pi*x), including x=0."""
    result = np.ones_like(x, dtype=np.float64)
    nonzero = np.abs(x) > 1e-12
    result[nonzero] = (
        np.sin(np.pi * x[nonzero]) /
        (np.pi * x[nonzero])
    )
    return result


def custom_resample(signal, factor, output_length):
    if len(signal) == 0:
        raise ValueError("Cannot resample an empty signal.")

    if factor <= 0:
        raise ValueError("Resampling factor must be positive.")

    # Sinc kernel radius.
    radius = max(16, int(16 * max(1.0, factor)))
    offsets = np.arange(-radius, radius + 1)

    output = np.zeros(output_length, dtype=np.float64)

    # Reduce cutoff when downsampling to limit aliasing.
    cutoff = min(1.0, 1.0 / factor)
    block_size = 1024

    for start in range(0, output_length, block_size):
        end = min(start + block_size, output_length)

        positions = np.arange(start, end) * factor
        centers = np.floor(positions).astype(int)

        indices = centers[:, None] + offsets[None, :]
        distances = positions[:, None] - indices

        # Raised-cosine window for the sinc kernel.
        window = np.where(
            np.abs(distances) <= radius,
            0.5 + 0.5 * np.cos(
                np.pi * distances / radius
            ),
            0.0
        )

        weights = (
            cutoff * sinc_manual(cutoff * distances) * window
        )

        # Ignore input positions outside the signal.
        valid = (indices >= 0) & (indices < len(signal))
        weights *= valid

        safe_indices = np.clip(indices, 0, len(signal) - 1)

        # Normalize weights to preserve constant signal levels.
        weight_sum = np.sum(weights, axis=1, keepdims=True)
        weights /= np.where(
            np.abs(weight_sum) > 1e-12,
            weight_sum,
            1.0
        )

        output[start:end] = np.sum(
            signal[safe_indices] * weights, axis=1
        )

    return output


# ============================================================
# PITCH SHIFTING
# ============================================================

def pitch_shift(signal, pitch_factor):
    if not 0.5 <= pitch_factor <= 2.0:
        raise ValueError(
            "Choose a pitch factor between 0.5 and 2.0."
        )

    if len(signal) < N_FFT // 2:
        raise ValueError(
            f"Audio is too short. Use at least {N_FFT // 2} samples."
        )

    # 1. Convert audio into its time-frequency representation.
    spectrum = stft(signal)

    # 2. Time-stretch using the Phase Vocoder.
    modified_spectrum = phase_vocoder(spectrum, pitch_factor)

    # 3. Convert the modified spectrum back to audio.
    stretched_signal = istft(
        modified_spectrum, len(signal), pitch_factor
    )

    # 4. Resample to restore the original duration while changing pitch.
    modified_signal = custom_resample(
        stretched_signal, pitch_factor, len(signal)
    )

    return modified_signal[:len(signal)]


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("================================")
    print("       DSP VOICE CHANGER")
    print("        PHASE VOCODER")
    print("================================")

    PITCH_FACTOR  = float(input("\nEnter pitch factor (e.g. 1.5 or 0.8): "))

    print(f"\nPitch factor selected: {PITCH_FACTOR}")
    print("\nPlease select an audio file...")

    audio_path = load_audio_file()
    INPUT_FILE=audio_path;
    if audio_path is None:
        print("Program cancelled.")
        exit()

    print("\nSelected file:", os.path.basename(audio_path))
    

    original, sample_rate = load_audio(audio_path)
    original_duration = len(original) / sample_rate

    print("\nProcessing audio...")
    modified = pitch_shift(original, PITCH_FACTOR)

    # Prevent clipping before writing the WAV file.
    peak = np.max(np.abs(modified))
    if peak > 0.99:
        modified = modified * (0.99 / peak)

    output_folder = os.path.dirname(OUTPUT_FILE)
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    sf.write(OUTPUT_FILE, modified, sample_rate)

    modified_duration = len(modified) / sample_rate

    print("\nProcessing completed!")
    print("Original duration:", original_duration, "seconds")
    print("Modified duration:", modified_duration, "seconds")
    print("Original samples:", len(original))
    print("Modified samples:", len(modified))
    print("Pitch factor:", PITCH_FACTOR)
    print("Output saved as:", OUTPUT_FILE)

    # Plot the original and modified waveforms.
    time_original = np.arange(len(original)) / sample_rate
    time_modified = np.arange(len(modified)) / sample_rate

    plt.figure(figsize=(12, 7))

    plt.subplot(2, 1, 1)
    plt.plot(time_original, original)
    plt.title("Original Voice")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(time_modified, modified)
    plt.title("Modified Voice")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
