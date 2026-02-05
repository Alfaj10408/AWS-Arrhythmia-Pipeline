"""
SageMaker Inference Handler for Arrhythmia Detection

Implements a cloud-native inference service designed for
real-time ECG arrhythmia monitoring using AWS SageMaker.

This script:
- Loads a trained arrhythmia model
- Accepts streaming ECG data via JSON
- Performs preprocessing
- Returns anomaly predictions with latency awareness
"""

import json
import time
import numpy as np
import torch

from models.arrhythmia_model import ArrhythmiaModel
from inference.preprocess import preprocess_ecg


# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------

def load_model(model_dir: str = "/opt/ml/model"):
    """
    Loads the arrhythmia detection model.

    SageMaker automatically mounts model artifacts to /opt/ml/model.
    """
    model = ArrhythmiaModel()
    model_path = f"{model_dir}/arrhythmia_model.pth"

    try:
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
    except FileNotFoundError:
        # Fallback to randomly initialized weights (demo mode)
        pass

    model.eval()
    return model


MODEL = load_model()


# ---------------------------------------------------------
# Input / Output Handlers
# ---------------------------------------------------------

def input_fn(request_body, content_type="application/json"):
    """
    Parses incoming request data.

    Expected JSON format:
    {
        "ecg_signal": [float, float, ...],
        "sampling_rate": 250
    }
    """
    if content_type == "application/json":
        data = json.loads(request_body)
        return data
    else:
        raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data, model):
    """
    Runs ECG preprocessing and arrhythmia inference.
    """
    start_time = time.time()

    ecg_signal = np.array(input_data["ecg_signal"], dtype=np.float32)
    sampling_rate = input_data.get("sampling_rate", 250)

    # Preprocess ECG
    ecg_tensor = preprocess_ecg(ecg_signal, sampling_rate)

    with torch.no_grad():
        logits = model(ecg_tensor)
        prob = torch.sigmoid(logits).item()

    inference_time_ms = (time.time() - start_time) * 1000

    result = {
        "arrhythmia_probability": round(prob, 4),
        "prediction": "abnormal" if prob > 0.5 else "normal",
        "latency_ms": round(inference_time_ms, 2)
    }

    return result


def output_fn(prediction, accept="application/json"):
    """
    Formats inference output.
    """
    if accept == "application/json":
        return json.dumps(prediction), accept
    else:
        raise ValueError(f"Unsupported accept type: {accept}")


# ---------------------------------------------------------
# Local Testing Entry Point
# ---------------------------------------------------------

if __name__ == "__main__":
    # Simple local test
    dummy_request = {
        "ecg_signal": np.random.randn(2500).tolist(),
        "sampling_rate": 250
    }

    result = predict_fn(dummy_request, MODEL)
    print(json.dumps(result, indent=2))
