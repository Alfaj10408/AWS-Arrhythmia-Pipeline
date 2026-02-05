# ☁️ Cloud-Native Arrhythmia Monitoring Pipeline  
### Scalable, Low-Latency ECG Inference for Remote Patient Monitoring

> A production-oriented, cloud-native machine learning pipeline designed to ingest **streaming ECG data** and perform **real-time arrhythmia detection** using **AWS SageMaker**, **Docker**, and deep learning models optimized for **low-latency healthcare inference**.

![Cloud](https://img.shields.io/badge/Platform-AWS%20SageMaker-orange)
![Docker](https://img.shields.io/badge/Container-Docker-blue)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare%20AI-informational)
![Latency](https://img.shields.io/badge/Inference-Real--Time-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

---

## 🚀 Motivation

Remote patient monitoring systems require more than accurate models — they demand:

- **Low-latency inference**
- **Scalable deployment**
- **Robust streaming ingestion**
- **Operational observability**

This project focuses on the **deployment and system architecture** aspects of healthcare AI by simulating a **real-world ECG arrhythmia monitoring service** deployed in the cloud.

---

## 🧠 Core Idea

Instead of focusing solely on model accuracy, this project demonstrates how to:

- Containerize an ECG inference service
- Deploy it as a **real-time SageMaker endpoint**
- Ingest **streaming ECG signals**
- Monitor **latency and performance**
- Design for **remote patient monitoring at scale**

---

## 🏗 High-Level Architecture

ECG Wearable / Stream
↓
ECG Stream Simulator
↓
Dockerized Inference Service
↓
AWS SageMaker Real-Time Endpoint
↓
Arrhythmia Detection Model
↓
Predictions + Latency Metrics



---

## ✨ Key Features

- ☁️ **Cloud-native inference architecture**
- 🐳 **Dockerized ECG inference service**
- 🫀 **Lightweight 1D CNN for arrhythmia detection**
- ⚡ **Low-latency, real-time predictions**
- 📈 **Latency monitoring (p50 / p95 / p99)**
- 🔄 **Streaming ECG simulation**
- 📦 **SageMaker deployment automation**

---

## 🛠 Tech Stack

| Component | Technology |
|--------|-----------|
| Language | Python |
| ML Framework | PyTorch |
| Model | 1D CNN (ECG) |
| Containerization | Docker |
| Cloud Platform | AWS SageMaker |
| Streaming | HTTP-based simulation |
| Monitoring | Custom latency metrics |
| Domain | Remote Patient Monitoring |

---

## 📂 Project Structure

Cloud-Native-Arrhythmia-Monitoring/
│
├── docker/
│ └── Dockerfile
│
├── inference/
│ ├── preprocess.py
│ └── predictor.py
│
├── models/
│ └── arrhythmia_model.py
│
├── sagemaker/
│ ├── deploy_endpoint.py
│ └── endpoint_config.yaml
│
├── streaming/
│ └── ecg_stream_simulator.py
│
├── monitoring/
│ └── latency_metrics.py
│
├── requirements.txt
└── README.md



---

## 🫀 Arrhythmia Detection Model

- Lightweight **1D CNN**
- Optimized for **real-time inference**
- Adaptive pooling for variable-length ECG signals
- Binary classification: *normal vs abnormal rhythm*

The model design prioritizes **latency and robustness** over architectural complexity.

---

## ⚡ Real-Time Inference Flow

1️⃣ ECG window received via HTTP  
2️⃣ Lightweight preprocessing (windowing + normalization)  
3️⃣ CNN-based arrhythmia inference  
4️⃣ Prediction + latency measurement returned  

Typical output:
```json
{
  "prediction": "normal",
  "arrhythmia_probability": 0.12,
  "latency_ms": 18.4
}



▶️ Usage


1️⃣ Build Docker image
docker build -t arrhythmia-inference -f docker/Dockerfile .

2️⃣ Deploy SageMaker endpoint
python sagemaker/deploy_endpoint.py

3️⃣ Simulate ECG streaming
python streaming/ecg_stream_simulator.py