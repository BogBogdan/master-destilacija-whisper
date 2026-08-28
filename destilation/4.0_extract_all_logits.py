"""
PROGRAM 0 — Jednokratna ekstrakcija i čuvanje logita učitelja za CEO BAZEN
==========================================================================
Pokreće se JEDNOM na jačoj mašini sa GPU-om.

Šta radi:
  1. Učitava ceo dataset (~41.000 uzoraka) iz pickle fajla ili bazen.jsonl.
  2. Propušta sve uzorke kroz Whisper Large v3 (128 mel kanala) sa teacher-forcingom.
  3. Poravnava vokabular (seče/remapira na 51865).
  4. Snima logite u safetensors fajlove po UID-ju (ime wav fajla bez ekstenzije):
     npr. teacher_logits_all/uzorak_0001.safetensors
  5. Preskače već obrađene fajlove (omogućava nastavak prekinutog posla).
"""

import os
import sys
import types
import pickle
import json

import numpy as np
import torch
import soundfile as sf
from torch.utils.data import DataLoader
from safetensors.torch import save_file
from transformers import WhisperForConditionalGeneration

# Patch za Windows.
sys.modules["aifc"] = types.ModuleType("aifc")
sys.modules["sunau"] = types.ModuleType("sunau")
sys.modules["chunk"] = types.ModuleType("chunk")

from distill_utils import (
    TEACHER_MODEL_ID, PKL_DATASET_PATH, LOGITS_DIR, STUDENT_VOCAB_SIZE,
    IGNORE_INDEX, TOP_K, TEMPERATURE, build_processor, build_logit_aligner,
)

# Putanja gde se čuvaju svi pre-izvučeni logiti
LOGITS_DIR_ALL = os.environ.get("LOGITS_DIR_ALL", os.path.join(os.path.dirname(__file__), "..", "final_error_relearning", "podaci", "logiti", "bazen"))
EXTRACT_BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 16))
MAX_TOKENS = 445
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 4))

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = build_processor()
teacher_processor = build_processor(TEACHER_MODEL_ID)


def load_all_samples():
    """Učitava sve putanje i recenice iz pkl ili bazen.jsonl."""
    pkl_path = PKL_DATASET_PATH
    bazen_jsonl = os.path.join(os.path.dirname(__file__), "..", "final_error_relearning", "podaci", "bazen.jsonl")

    paths, sentences, uids = [], [], []

    if os.path.exists(bazen_jsonl):
        print(f"Učitavam bazen iz: {bazen_jsonl}")
        with open(bazen_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("prosao", True):
                        wav_p = item.get("wav")
                        uid = item.get("uid") or os.path.splitext(os.path.basename(wav_p))[0]
                        # Razrešavanje realne putanje
                        if not os.path.exists(wav_p):
                            sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "final_error_relearning")))
                            import common as c
                            wav_p = c.putanja(wav_p)
                        paths.append(wav_p)
                        sentences.append(item.get("tekst", ""))
                        uids.append(uid)
    else:
        print(f"Učitavam dataset iz: {pkl_path}")
        with open(pkl_path, "rb") as f:
            podaci = pickle.load(f)
        for key_x, key_y in [("X_train", "y_train"), ("X_val", "y_val"), ("X_test", "y_test")]:
            if key_x in podaci and key_y in podaci:
                for p, s in zip(podaci[key_x], podaci[key_y]):
                    uid = os.path.splitext(os.path.basename(str(p).replace("\\", "/")))[0]
                    paths.append(p)
                    sentences.append(s)
                    uids.append(uid)

    return paths, sentences, uids


class AllAudioTextDataset(torch.utils.data.Dataset):
    def __init__(self, paths, sentences, uids):
        self.items = []
        preskoceno = 0
        for i, (p, s, u) in enumerate(zip(paths, sentences, uids)):
            student_labels = processor.tokenizer(s).input_ids
            teacher_labels = teacher_processor.tokenizer(s).input_ids

            if len(student_labels) != len(teacher_labels) or len(student_labels) > MAX_TOKENS:
                preskoceno += 1
                continue

            self.items.append({
                "idx": i, "uid": u, "path": p, "sentence": s,
                "labels": student_labels,
                "teacher_labels": teacher_labels,
            })

        if preskoceno:
            print(f"[UPOZORENJE] Preskočeno {preskoceno} primera (dužina tokenizacije).")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        audio_path = item["path"]
        if not os.path.exists(audio_path):
            try:
                sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "final_error_relearning")))
                import common as c
                audio_path = c.putanja(audio_path)
            except Exception:
                audio_path = audio_path.replace("\\", os.sep)
        try:
            audio, sr = sf.read(audio_path)
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        except Exception as e:
            print(f"[UPOZORENJE] Greška pri učitavanju {audio_path}: {e}")
            audio = np.zeros(16000)

        feat = teacher_processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        return {
            "idx": item["idx"],
            "uid": item["uid"],
            "sentence": item["sentence"],
            "path": item["path"],
            "input_features": torch.tensor(feat),
            "labels": item["labels"],
            "teacher_labels": item["teacher_labels"],
        }


def collate(features):
    input_features = [{"input_features": f["input_features"]} for f in features]
    batch = teacher_processor.feature_extractor.pad(input_features, return_tensors="pt")

    label_features = [{"input_ids": f["labels"]} for f in features]
    labels_batch = processor.tokenizer.pad(label_features, return_tensors="pt")

    teacher_label_features = [{"input_ids": f["teacher_labels"]} for f in features]
    teacher_labels_batch = teacher_processor.tokenizer.pad(teacher_label_features, return_tensors="pt")

    true_lengths = labels_batch.attention_mask.sum(dim=1).tolist()

    batch["labels"] = labels_batch["input_ids"]
    teacher_labels = teacher_labels_batch["input_ids"].masked_fill(
        teacher_labels_batch.attention_mask.ne(1), IGNORE_INDEX
    )
    batch["teacher_labels"] = teacher_labels
    batch["true_lengths"] = torch.tensor(true_lengths)
    batch["idx"] = torch.tensor([f["idx"] for f in features])
    batch["uid"] = [f["uid"] for f in features]
    batch["sentence"] = [f["sentence"] for f in features]
    batch["path"] = [f["path"] for f in features]
    return batch


def main():
    os.makedirs(LOGITS_DIR_ALL, exist_ok=True)
    paths, sentences, uids = load_all_samples()
    dataset = AllAudioTextDataset(paths, sentences, uids)
    print(f"Ukupno validnih primera za ekstrakciju: {len(dataset)}")
    print(f"Izlazni folder za logite bazena: {LOGITS_DIR_ALL}")

    loader = DataLoader(
        dataset,
        batch_size=EXTRACT_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
    )

    print(f"Učitavam učitelja: {TEACHER_MODEL_ID}...")
    teacher = WhisperForConditionalGeneration.from_pretrained(
        TEACHER_MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad = False

    align = build_logit_aligner(TEACHER_MODEL_ID)

    manifest = {}
    processed = 0
    from tqdm import tqdm
    pbar = tqdm(loader, desc="Ekstrakcija logita bazena")

    for batch in pbar:
        uids_batch = batch["uid"]
        true_lengths = batch["true_lengths"].tolist()

        # Provera postojanja: ako su svi iz batch-a već na disku, preskoči
        if all(os.path.exists(os.path.join(LOGITS_DIR_ALL, f"{u}.safetensors")) for u in uids_batch):
            for j, u in enumerate(uids_batch):
                manifest[u] = {
                    "audio_path": batch["path"][j],
                    "sentence": batch["sentence"][j],
                    "seq_len": true_lengths[j],
                    "logits_file": os.path.join(LOGITS_DIR_ALL, f"{u}.safetensors"),
                }
            processed += len(uids_batch)
            pbar.set_postfix({"sačuvano": processed})
            continue

        input_features = batch["input_features"].to(device)
        labels = batch["labels"].to(device)
        teacher_labels = batch["teacher_labels"].to(device)
        if device == "cuda":
            input_features = input_features.half()

        with torch.no_grad():
            outputs = teacher(input_features=input_features, labels=teacher_labels)
            logits = outputs.logits

        logits = align(logits)
        topk_values, topk_indices = torch.topk(logits.float(), TOP_K, dim=-1)

        topk_values = topk_values.detach().to("cpu").to(torch.float16)
        topk_indices = topk_indices.detach().to("cpu").to(torch.int32)
        labels_cpu = labels.detach().to("cpu")

        for j, u in enumerate(uids_batch):
            L = true_lengths[j]
            ex_values = topk_values[j, :L].contiguous()
            ex_indices = topk_indices[j, :L].contiguous()
            ex_labels = labels_cpu[j, :L].contiguous().to(torch.int64)

            fpath = os.path.join(LOGITS_DIR_ALL, f"{u}.safetensors")
            if not os.path.exists(fpath):
                save_file({
                    "topk_values": ex_values,
                    "topk_indices": ex_indices,
                    "labels": ex_labels,
                }, fpath)

            manifest[u] = {
                "audio_path": batch["path"][j],
                "sentence": batch["sentence"][j],
                "seq_len": L,
                "logits_file": fpath,
            }

        processed += len(uids_batch)
        pbar.set_postfix({"sačuvano": processed})
        if processed % 50 < EXTRACT_BATCH_SIZE:
            print(f"  Obrađeno {processed}/{len(dataset)} primera...", flush=True)

    manifest_path = os.path.join(LOGITS_DIR_ALL, "bazen_manifest.pkl")
    with open(manifest_path, "wb") as f:
        pickle.dump(manifest, f)

    print(f"\nGOTOVO! Svi logiti bazena sačuvani u: {LOGITS_DIR_ALL}")
    print(f"Manifest bazena: {manifest_path}")


if __name__ == "__main__":
    main()
