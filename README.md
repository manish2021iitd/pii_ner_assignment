# PII Entity Recognition for Noisy STT Transcripts

## Project Overview
This project implements a lightweight token-classification model to detect Personally Identifiable Information (PII) in noisy Speech-to-Text (STT) transcripts. It is optimized for high precision and low latency ($p95 < 20ms$ on CPU).

## Key Features
* **Model:** `distilbert-base-uncased` fine-tuned on synthetic noisy data.
* **Latency Optimization:** Implemented **Dynamic Quantization** (Int8) to achieve ~11ms inference time on CPU.
* **Data:** Custom synthetic dataset generator (`src/generate_data.py`) mimicking STT errors (e.g., "dot com", "one two three").

## Performance
* **PII Precision:** 1.00 (on synthetic validation set)
* **P95 Latency:** 10.96 ms (tested on CPU, batch_size=1)

## Setup & Usage
1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Generate Data:**
    ```bash
    python src/generate_data.py
    ```
3.  **Train Model:**
    ```bash
    python src/train.py --train data/train.jsonl --dev data/dev.jsonl --out_dir out
    ```
4.  **Run Inference:**
    ```bash
    python src/predict.py --model_dir out --input data/dev.jsonl --output out/dev_pred.json
    ```
5.  **Measure Latency:**
    ```bash
    python src/measure_latency.py --model_dir out --input data/dev.jsonl
    ```