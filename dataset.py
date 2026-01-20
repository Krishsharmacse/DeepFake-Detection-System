import os
import glob
import torch
import numpy as np
from datasets import Dataset, Audio
from transformers import (
    AutoFeatureExtractor, 
    AutoModelForAudioClassification, 
    TrainingArguments, 
    Trainer
)

# 1. SETUP PATHS AND MAPPINGS
DATA_DIR = r"C:\Users\ASUS\Desktop\Project\New Audio Data"

# The script will search inside these folders and ALL their subfolders
mapping = {
    "for-original": 0,  # Real
    "for-norm": 0,      # Real
    "for-rerec": 1,     # Fake/Deepfake
    "for-2sec": 1       # Fake/Deepfake
}

def load_local_dataset(data_dir):
    data_list = []
    for folder_name, label in mapping.items():
        base_folder_path = os.path.join(data_dir, folder_name)
        
        if not os.path.exists(base_folder_path):
            print(f"Warning: Top-level folder not found: {base_folder_path}")
            continue
            
        # '**' with recursive=True finds files in all sub-sub-folders
        search_pattern = os.path.join(base_folder_path, "**", "*.*")
        files = glob.glob(search_pattern, recursive=True)
        
        count = 0
        for file_path in files:
            if file_path.lower().endswith(('.wav', '.mp3', '.m4a')):
                data_list.append({
                    "audio": file_path, 
                    "label": label
                })
                count += 1
        print(f"Successfully indexed {count} files from: {folder_name}")
    
    if not data_list:
        raise ValueError(f"No audio files found! Check {data_dir} and your folder names.")
        
    ds = Dataset.from_list(data_list)
    return ds.cast_column("audio", Audio(sampling_rate=16000))

# 2. MODEL & PREPROCESSING SETUP
model_id = "facebook/wav2vec2-base"
feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)

def preprocess_function(examples):
    audio_arrays = [x["array"] for x in examples["audio"]]
    # Extract features (the 'input_values' required by Wav2Vec2)
    inputs = feature_extractor(
        audio_arrays, 
        sampling_rate=16000, 
        max_length=16000 * 3, # Use 3 seconds of audio per clip
        truncation=True,
        padding="max_length"
    )
    inputs["labels"] = examples["label"]
    return inputs

# 3. EXECUTION FLOW
print("Step 1: Loading and Indexing Data...")
raw_dataset = load_local_dataset(DATA_DIR)
split_ds = raw_dataset.train_test_split(test_size=0.2)

print("Step 2: Preprocessing Audio (Converting to Tensors)...")
encoded_dataset = split_ds.map(
    preprocess_function, 
    remove_columns=["audio"], 
    batched=True
)

print("Step 3: Initializing Wav2Vec 2.0 Model...")
model = AutoModelForAudioClassification.from_pretrained(
    model_id, 
    num_labels=2,
    label2id={"Real": 0, "Fake": 1},
    id2label={0: "Real", 1: "Fake"}
)

# 4. TRAINING CONFIGURATION
training_args = TrainingArguments(
    output_dir="./deepfake_detector_results",
    eval_strategy="epoch",        # Updated for Transformers v4.57+
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=4, 
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir='./logs',
    load_best_model_at_end=True,
    remove_unused_columns=False, # Prevents dropping the 'input_values' column
    fp16=torch.cuda.is_available(),
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": (predictions == labels).astype(np.float32).mean().item()}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"],
    compute_metrics=compute_metrics,
)

# 5. START TRAINING
if __name__ == "__main__":
    print("\nStarting Training. This will take time depending on your hardware...")
    trainer.train()
    
    # Save the final results
    model.save_pretrained("./final_deepfake_detector")
    feature_extractor.save_pretrained("./final_deepfake_detector")
    print("\nSUCCESS: Model saved to './final_deepfake_detector'")