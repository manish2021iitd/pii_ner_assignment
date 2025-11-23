import json
import time
import argparse
import statistics
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--runs", type=int, default=50)
    args = ap.parse_args()

    # Force CPU for latency measurement (as per assignment requirement)
    device = "cpu"
    
    # --- FIX FOR MAC / APPLE SILICON ---
    # This line prevents the "NoQEngine" error
    torch.backends.quantized.engine = 'qnnpack'
    # -----------------------------------
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    
    # --- OPTIMIZATION START ---
    print("Applying Dynamic Quantization for Latency Optimization...")
    try:
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    except Exception as e:
        print(f"Quantization Warning: {e}")
        print("Continuing without quantization (Latency might be higher)...")
    # --- OPTIMIZATION END ---
    
    model.to(device)
    model.eval()

    # 1. Load texts
    texts = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])

    if not texts:
        print("Error: No texts found in input file.")
        return

    # 2. Warmup
    print("Warming up...")
    dummy_input = tokenizer(
        texts[0], 
        return_tensors="pt", 
        truncation=True, 
        max_length=args.max_length
    ).to(device)
    
    for _ in range(10):
        with torch.no_grad():
            _ = model(**dummy_input)

    # 3. Measurement Loop
    times_ms = []
    print(f"Measuring latency over {args.runs} runs...")
    
    for i in range(args.runs):
        text = texts[i % len(texts)]
        
        inputs = tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=args.max_length
        ).to(device)
        
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(**inputs)
        end = time.perf_counter()
        
        times_ms.append((end - start) * 1000.0)

    # 4. Statistics
    p50 = statistics.median(times_ms)
    times_sorted = sorted(times_ms)
    idx_p95 = int(0.95 * len(times_sorted)) - 1
    p95 = times_sorted[max(0, idx_p95)]

    print(f"Latency stats (batch_size=1, CPU):")
    print(f"  P50: {p50:.2f} ms")
    print(f"  P95: {p95:.2f} ms")
    
    if p95 <= 20:
        print("SUCCESS: Latency target met (< 20ms)!")
    else:
        print(f"WARNING: Latency target missed ({p95:.2f}ms > 20ms).")

if __name__ == "__main__":
    main()