                                                ***DSP Voice Changer – Phase Vocoder****

 **Project Overview

DSP Voice Changer is a Python-based Digital Signal Processing application that allows users to change the pitch of audio files while preserving their original duration.

The project uses the **Phase Vocoder** technique based on Short-Time Fourier Transform (STFT) and Inverse Short-Time Fourier Transform (ISTFT).

The application works offline and allows users to load audio files, select a pitch factor, process the audio, and save the modified result.

--Features

- Load audio files from the computer.
- Enter a custom pitch factor.
- Increase or decrease audio pitch.
- Preserve the original audio duration.
- Process audio offline.
- Save the processed audio as a WAV file.
- Standalone Windows executable (.exe).

###Pitch Factor Examples

| Pitch Factor | Effect               |
| ------------ | -------------------- |
| 0.5          | Lower pitch          |
| 0.8          | Slightly lower pitch |
| 1.0          | Original pitch       |
| 1.5          | Higher pitch         |
| 2.0          | Much higher pitch    |

###DSP Processing Pipeline

The application follows these processing steps:

1. Audio Loading
2. Short-Time Fourier Transform (STFT)
3. Magnitude and Phase Extraction
4. Phase Unwrapping
5. Phase Accumulation
6. Custom Interpolation
7. Pitch Shifting
8. Inverse Short-Time Fourier Transform (ISTFT)
9. Audio Output

###Project Structure

```text
DSP-Voice-Changer/
│  ├ main code 
├     ├── main.py
      ├dist ── 
├       ├── DSP_Voice_Changer.exe
│
├── samples/
│   ├── sample1.wav
│   └── sample2.wav
│
└── README.md
```

## 🛠️ Technologies Used

- Python
- NumPy
- SciPy
- SoundFile
- Matplotlib
- Tkinter

-- How to Run

### Option 1: Using the Windows Executable

1. Download the repository.
2. Open the project folder.
3. Double-click `DSP_Voice_Changer.exe`.
4. open main code
5. open dist
6. run the program;
7. Select an audio file.
8. Enter your desired pitch factor.
9. Start processing.
10. Save the output audio.

No Python installation is required when using the standalone executable.

### Option 2: Running the Python Source Code

the required libraries:

 (numpy scipy soundfile matplotlib)
```

##  Project Objective

 to apply Digital Signal Processing concepts to a practical audio-processing application.

It demonstrates how frequency-domain analysis and phase manipulation can be used to change audio pitch while maintaining the original duration.

## 👥 Team Members

| Name                  | Contribution |
| --------------------- | ------------ |
| كيرلس مجدي شوقي; | main code.py |
|  id :2023170450       |              |
|                       |              |
|                       |              |


