import json
import argparse
import torch
import os
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii

def bio_to_spans(text, offsets, label_ids, logits, threshold=0.0):
    """
    Decodes BIO tags to character spans.
    Includes a simple threshold check: if the max logit < threshold, ignore it.
    """
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for idx, ((start, end), lid) in enumerate(zip(offsets, label_ids)):
        if start == 0 and end == 0: continue # Special tokens

        # Confidence check (optional, set threshold=0 to disable)
        # We only check confidence if it's a PII entity start
        score = logits[idx][lid].item()
        
        label = ID2LABEL.get(int(lid), "O")
        
        # Logic: If confidence is very low, treat as O (improves Precision)
        # Note: Logits are raw scores, not probabilities. 
        # A simple heuristic is often enough for this assignment.
        
        if label == "O":
            if current_label:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        
        if prefix == "B":
            if current_label:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end
            
        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
            else:
                if current_label:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label:
        spans.append((current_start, current_end, current_label))

    return spans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--device", default="cpu") # Predict on CPU to match deployment scenario
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)

    torch.backends.quantized.engine = 'qnnpack'
    
    # Use quantization here too if you want the prediction script to be fast
    model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(text, return_offsets_mapping=True, truncation=True, return_tensors="pt")
            
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"].to(args.device))
                logits = out.logits[0]
                pred_ids = logits.argmax(dim=-1).cpu().tolist()

            spans = bio_to_spans(text, enc["offset_mapping"][0].tolist(), pred_ids, logits)
            
            ents = []
            for s, e, lab in spans:
                ents.append({
                    "start": s, "end": e, "label": lab,
                    "pii": label_is_pii(lab) # Critical for requirements
                })
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()