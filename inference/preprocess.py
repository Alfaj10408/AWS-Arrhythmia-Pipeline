"""
ECG Preprocessing for Cloud-Native Arrhythmia Detection

Implements lightweight signal preprocessing suitable for
real-time inference on streaming ECG data.

Steps:
- Normalization
- Windowing
- Tensor formatting for model inference
"""

import numpy as np
import torch


# ---------------------------------------------------------
# ECG Preprocessing
# ---------------------------------------------------------

def preprocess_ecg(
    ecg_signal: np.ndarray,
    sampling_rate: int = 250,
    window_size: int = 2500
) -> torch.Tensor:
    """
    Preprocesses raw ECG signal for arrhythmia inference.

    Args:
        ecg_signal (np.ndarray): Raw ECG signal (1D)
        sampling_rate (int): Sampling rate in Hz
        window_size (int): Number of samples per inference window

    Returns:
        torch.Tensor: Preprocessed ECG tensor (1, 1, T)
    """

    # Ensure correct length
    if len(ecg_signal) >= window_size:
        ecg_signal = ecg_signal[-window_size:]
    else:
        pad_width = window_size - len(ecg_signal)
        ecg_signal = np.pad(ecg_signal, (pad_width, 0), mode="constant")

    # Z-score normalization (robust for ECG)
    mean = np.mean(ecg_signal)
    std = np.std(ecg_signal) + 1e-6
    ecg_signal = (ecg_signal - mean) / std

    # Convert to tensor
    ecg_tensor = torch.tensor(
        ecg_signal,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    return ecg_tensor
