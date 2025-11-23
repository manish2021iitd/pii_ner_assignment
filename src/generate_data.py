import json
import random
from faker import Faker
#from tqdm import tqdm

fake = Faker()

def noisy_stt_conversion(text, is_entity=False):
    """
    Converts clean text to 'noisy' STT format:
    - Lowercase
    - 'dot', 'at' replacements for emails/urls
    - Digits to words (simplistic)
    - Remove punctuation
    """
    # Basic normalization
    text = text.lower()
    
    # Specific PII noises
    text = text.replace("@", " at ").replace(".", " dot ")
    
    # Phonetic/STT artifacts for numbers
    digit_map = {
        "0": " zero ", "1": " one ", "2": " two ", "3": " three ", "4": " four ",
        "5": " five ", "6": " six ", "7": " seven ", "8": " eight ", "9": " nine "
    }
    for d, w in digit_map.items():
        text = text.replace(d, w)
        
    # Remove remaining punctuation
    text = text.replace("-", " ").replace(",", "").replace("?", "").replace("!", "")
    
    return " ".join(text.split())

def generate_entry(uid):
    # Templates with placeholders
    templates = [
        ("my email is {EMAIL}", "EMAIL"),
        ("contact me at {EMAIL}", "EMAIL"),
        ("my phone is {PHONE}", "PHONE"),
        ("call {PHONE}", "PHONE"),
        ("i live in {CITY}", "CITY"),
        ("traveling to {LOCATION}", "LOCATION"),
        ("my name is {PERSON_NAME}", "PERSON_NAME"),
        ("this is {PERSON_NAME}", "PERSON_NAME"),
        ("card number {CREDIT_CARD}", "CREDIT_CARD"),
        ("meeting on {DATE}", "DATE"),
        ("born on {DATE}", "DATE"),
        ("located at {LOCATION}", "LOCATION"),
    ]
    
    temp_text, label = random.choice(templates)
    
    # Generate raw entity value
    if label == "EMAIL": val = fake.email()
    elif label == "PHONE": val = fake.phone_number()
    elif label == "CITY": val = fake.city()
    elif label == "LOCATION": val = fake.address()
    elif label == "PERSON_NAME": val = fake.name()
    elif label == "CREDIT_CARD": val = fake.credit_card_number()
    elif label == "DATE": val = str(fake.date())
    
    # Noise the value specifically
    noisy_val = noisy_stt_conversion(val, is_entity=True)
    
    # Construct the full sentence
    prefix = temp_text.split("{")[0]
    noisy_prefix = noisy_stt_conversion(prefix)
    
    # Calculate offsets
    # Space logic: prefix + space + value
    full_text = f"{noisy_prefix} {noisy_val}".strip()
    if not noisy_prefix:
        start = 0
    else:
        start = len(noisy_prefix) + 1 # +1 for the space
    
    end = start + len(noisy_val)
    
    return {
        "id": f"utt_{uid:04d}",
        "text": full_text,
        "entities": [
            {"start": start, "end": end, "label": label}
        ]
    }

def main():
    # Generate Train (800 samples)
    with open("data/train.jsonl", "w") as f:
        for i in range(800):
            f.write(json.dumps(generate_entry(i)) + "\n")
            
    # Generate Dev (200 samples)
    with open("data/dev.jsonl", "w") as f:
        for i in range(200):
            f.write(json.dumps(generate_entry(i + 800)) + "\n")

    print("Generated data/train.jsonl and data/dev.jsonl")

if __name__ == "__main__":
    main()