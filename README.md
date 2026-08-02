# Speech Command Classification using CNN (PyTorch)

## Overview

This project implements a **Convolutional Neural Network (CNN)** to classify spoken words from the **Google Speech Commands** dataset using **PyTorch** and **TorchAudio**.

The audio files are converted into **Mel Spectrograms**, which are treated as images and classified by a CNN.

---

## Features

- Uses the **SpeechCommands** dataset from TorchAudio.
- Converts raw audio into **Mel Spectrograms**.
- Pads or trims audio clips to a fixed length.
- Uses a CNN for feature extraction.
- Uses `LazyLinear` to automatically determine input feature size.
- Trains using the Adam optimizer and CrossEntropyLoss.

---

## Technologies Used

- Python
- PyTorch
- TorchAudio

---

## Dataset

The project uses the built-in **SpeechCommands** dataset.

Example labels include:

- yes
- no
- up
- down
- left
- right
- on
- off
- stop
- go

The validation subset is loaded using:

```python
dataset = SPEECHCOMMANDS(
    root="./data",
    download=True,
    subset="validation"
)
```

---

## Preprocessing

Each audio clip undergoes the following preprocessing steps:

1. Pad or trim waveform to **16000 samples** (1 second).
2. Convert waveform into a **Mel Spectrogram** with **64 Mel bands**.
3. Convert amplitudes to the **Decibel (dB)** scale.

---

## Model Architecture

```
Input Waveform
        │
        ▼
 Pad / Trim (16000 samples)
        │
        ▼
 Mel Spectrogram
        │
        ▼
 Amplitude to dB
        │
        ▼
 Add Channel Dimension
        │
        ▼
Conv2D (1 → 16)
        │
      ReLU
        │
   MaxPool2D
        │
        ▼
Conv2D (16 → 32)
        │
      ReLU
        │
   MaxPool2D
        │
        ▼
Flatten
        │
        ▼
LazyLinear(128)
        │
      ReLU
        │
        ▼
Linear
        │
        ▼
Predicted Speech Command
```

---

## CNN Architecture

| Layer | Output |
|--------|---------|
| Conv2D (1 → 16) | Feature Maps |
| ReLU | Activation |
| MaxPool2D | Downsampling |
| Conv2D (16 → 32) | Feature Maps |
| ReLU | Activation |
| MaxPool2D | Downsampling |
| Flatten | 1D Vector |
| LazyLinear | 128 Neurons |
| ReLU | Activation |
| Linear | Number of Classes |

---

## Training

Loss Function:

```python
nn.CrossEntropyLoss()
```

Optimizer:

```python
torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

Training is performed for **5 epochs**.

---

## Project Workflow

```
SpeechCommands Dataset
        │
        ▼
Load Audio Files
        │
        ▼
Pad / Trim Waveform
        │
        ▼
Mel Spectrogram
        │
        ▼
Amplitude to dB
        │
        ▼
Create Mini Batches
        │
        ▼
CNN
        │
        ▼
Classification
        │
        ▼
Loss Computation
        │
        ▼
Backpropagation
        │
        ▼
Weight Update
```

---

## How to Run

Clone the repository:

```bash
git clone <repository-url>
```

Install dependencies:

```bash
pip install torch torchaudio
```

Run:

```bash
python main.py
```

The dataset will be downloaded automatically on the first run.

---

## Output

Example:

```
loss is 2.1354 in epoch of 1
loss is 1.6248 in epoch of 2
loss is 1.2387 in epoch of 3
loss is 0.9815 in epoch of 4
loss is 0.7642 in epoch of 5
```

---

## Future Improvements

- Train using the **training** subset instead of the validation subset.
- Evaluate accuracy on the testing dataset.
- Add dropout and batch normalization.
- Use data augmentation techniques.
- Experiment with deeper CNN architectures such as ResNet.
- Save and load trained models.

---

## Author

**Shahid Farhan KP**
