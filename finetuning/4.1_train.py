import os
import torch
import pickle
from datasets import Dataset, DatasetDict
from transformers import (
    WhisperFeatureExtractor, 
    WhisperTokenizer, 
    WhisperProcessor, 
    WhisperForConditionalGeneration, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer,
)
from dataclasses import dataclass
from typing import Any, Dict, List
import sys
import types
import soundfile as sf
import numpy as np

# Patch-ovanje modula za Windows kompatibilnost
sys.modules['aifc'] = types.ModuleType('aifc')
sys.modules['sunau'] = types.ModuleType('sunau')
sys.modules['chunk'] = types.ModuleType('chunk')

# 1. DATA COLLATOR
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_features = []
        for feature in features:
            try:
                audio_array, samplerate = sf.read(feature["audio_path"])
                if samplerate != 16000:
                    import librosa
                    audio_array = librosa.resample(audio_array, orig_sr=samplerate, target_sr=16000)
            except Exception as e:
                print(f"Greška pri učitavanju {feature['audio_path']}: {e}")
                audio_array = np.zeros(16000)
            
            feat = self.processor.feature_extractor(audio_array, sampling_rate=16000).input_features[0]
            input_features.append({"input_features": feat})
            
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

# --- PODEŠAVANJA ---
PKL_DATASET_PATH = "./../serbian_multi_dataset/pickle/finalna_data_split.pkl"
MODEL_ID = "openai/whisper-tiny"
OUTPUT_DIR = "./whisper-tiny-serbian-stt"

# 2. PRIPREMA PROCESORA
tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language="serbian", task="transcribe")
feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID)
processor = WhisperProcessor.from_pretrained(MODEL_ID, language="serbian", task="transcribe")

# 3. GLAVNA FUNKCIJA
def main():
    print(f"Učitavam podatke iz pickle fajla: {PKL_DATASET_PATH}...")
    
    with open(PKL_DATASET_PATH, "rb") as f:
        podaci = pickle.load(f)
    
    X_train, y_train = podaci["X_train"], podaci["y_train"]
    X_val, y_val = podaci["X_val"], podaci["y_val"]
    X_test, y_test = podaci["X_test"], podaci["y_test"]

    print(f"Učitano - Trening: {len(X_train)}, Validacija: {len(X_val)}, Test: {len(X_test)}")

    train_ds = Dataset.from_dict({"path": X_train, "sentence": y_train})
    val_ds = Dataset.from_dict({"path": X_val, "sentence": y_val})
    test_ds = Dataset.from_dict({"path": X_test, "sentence": y_test})

    def prepare_dataset(batch):
        batch["audio_path"] = batch["path"]
        batch["labels"] = tokenizer(batch["sentence"]).input_ids
        return batch

    print("Priprema i tokenizacija tekstualnih oznaka...")
    train_ds = train_ds.map(prepare_dataset, remove_columns=train_ds.column_names, num_proc=1)
    val_ds = val_ds.map(prepare_dataset, remove_columns=val_ds.column_names, num_proc=1)
    test_ds = test_ds.map(prepare_dataset, remove_columns=test_ds.column_names, num_proc=1)

    # --- FILTRIRANJE PREDUGAČKIH UZORAKA (Whisper max 448) ---
    MAX_TOKENS = 445
    print(f"Filtriram uzorke duže od {MAX_TOKENS} tokena...")
    
    train_ds = train_ds.filter(lambda x: len(x["labels"]) <= MAX_TOKENS)
    val_ds = val_ds.filter(lambda x: len(x["labels"]) <= MAX_TOKENS)
    test_ds = test_ds.filter(lambda x: len(x["labels"]) <= MAX_TOKENS)
    
    print(f"Nakon filtriranja - Trening: {len(train_ds)}, Validacija: {len(val_ds)}, Test: {len(test_ds)}")

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # 4. MODEL PODEŠAVANJA
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False 

    # 5. TRENING ARGUMENTI
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        warmup_steps=100,
        num_train_epochs=5,
        fp16=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        report_to=["none"],
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )

    print("Počinje finetuning modela...")
    trainer.train()

    print("\nPokrećem finalno testiranje na skrivenom (test) skupu...")
    test_metrics = trainer.evaluate(metric_key_prefix="test", eval_dataset=test_ds)
    print("Rezultati na testnom skupu:", test_metrics)

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Trening i evaluacija završeni! Model je sačuvan na: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()