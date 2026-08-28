"""
online_distill.py — ONLINE destilacija (jedan prolaz, bez snimanja logita na disk)
=================================================================================
Pokreće se na AWS GPU mašini (npr. T4 16 GB), gde i UČITELJ (large-v3) i UČENIK
(tiny) staju istovremeno u memoriju.

Prednosti u odnosu na offline (Program 1 + 2):
  - NIŠTA se ne snima na disk (nema 5 GB – 1 TB logita),
  - NEMA top-K aproksimacije -> KL se računa nad CELIM vokabularom,
  - bilo koja temperatura radi (ovde T=4 iz specifikacije, faktor T^2 ima smisla),
  - jedna skripta umesto dve.

Cena (pošteno): učiteljev forward se ponavlja svake epohe (ne jednom kao offline).
Učitelj je zamrznut (no_grad), pa nema backpropa kroz njega.

Tok po bačvu:
  1. Dvostruka tokenizacija: v3 labele za učitelja, tiny labele za učenika + CE.
  2. Učitelj forward (no_grad) -> poravnanje vokabulara (yue izbačen) -> [B,L,51865].
  3. Učenik forward -> logiti + CE loss (HF interno, maskira -100).
  4. L_total = alpha*CE + (1-alpha)*T^2*KL  (pun KL nad vokabularom).
  5. Backprop samo kroz učenika.
"""

import os
import sys
import types
import pickle

import numpy as np
import torch
import soundfile as sf
from dataclasses import dataclass
from typing import Any, Dict, List
from transformers import (
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# Patch za Windows (na AWS/Linux bezopasno).
sys.modules["aifc"] = types.ModuleType("aifc")
sys.modules["sunau"] = types.ModuleType("sunau")
sys.modules["chunk"] = types.ModuleType("chunk")

from distill_utils import (
    TEACHER_MODEL_ID, STUDENT_MODEL_ID, PKL_DATASET_PATH, OUTPUT_DIR,
    ALPHA, TEMPERATURE, IGNORE_INDEX,
    build_processor, build_logit_aligner, combined_distillation_loss,
)

# --- Lokalna podešavanja (16 GB GPU) ---
MAX_TOKENS = 445           # Whisper max kontekst dekodera je 448
BATCH_SIZE = 8             # konzervativno za 16 GB (v3 ~3GB + full-vocab KL tenzori)
GRAD_ACCUM = 4             # efektivni batch = 32
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4
NUM_WORKERS = 4            # na AWS/Linux može > 0 (na Windows-u stavi 0)

# --- Putanja do audio fajlova na OVOJ mašini (AWS) ---
# Putanje u pickle-u su Windows-stila (npr. ".../dataset_final\\uzorak_0001.wav").
# Na Linux-u backslash NIJE separator -> uzimamo samo ime fajla i spajamo ga sa
# AUDIO_ROOT (folder gde si prebacio .wav fajlove na AWS).
AUDIO_ROOT = os.path.expanduser("~/data/dataset_final")

device = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_audio_path(p: str) -> str:
    """
    Putanja iz pickle-a (Windows-stil) -> ispravna Linux putanja:
      './../datasets/dataset_final\\uzorak_0186.wav'  ->  AUDIO_ROOT/uzorak_0186.wav
    Uzima SAMO ime fajla (basename) i spaja ga sa AUDIO_ROOT.
    """
    norm = p.replace("\\", "/")          # backslash -> slash
    filename = os.path.basename(norm)    # samo ime fajla
    return os.path.join(AUDIO_ROOT, filename)

# Procesori: učenik (tiny) za snimane labele + CE, učitelj (v3) za teacher-forcing.
processor = build_processor()                          # tiny
teacher_processor = build_processor(TEACHER_MODEL_ID)  # v3


# =====================================================================
#  UČITAVANJE PODATAKA
# =====================================================================

def load_split(split: str):
    with open(PKL_DATASET_PATH, "rb") as f:
        podaci = pickle.load(f)
    mapping = {
        "train": ("X_train", "y_train"),
        "val":   ("X_val",   "y_val"),
        "test":  ("X_test",  "y_test"),
    }
    xk, yk = mapping[split]
    return podaci[xk], podaci[yk]


class OnlineDistillDataset(torch.utils.data.Dataset):
    """Za svaki primer vraća input_features + tiny labele + v3 (teacher) labele."""

    def __init__(self, paths, sentences):
        self.items = []
        preskoceno = 0
        for i, (p, s) in enumerate(zip(paths, sentences)):
            student_labels = processor.tokenizer(s).input_ids
            teacher_labels = teacher_processor.tokenizer(s).input_ids
            # Dužine MORAJU biti iste (tekst deljen; razlikuju se samo specijalni ID-jevi).
            if len(student_labels) != len(teacher_labels):
                preskoceno += 1
                continue
            if len(student_labels) > MAX_TOKENS:
                continue
            self.items.append({
                "path": p,
                "labels": student_labels,
                "teacher_labels": teacher_labels,
            })
        if preskoceno:
            print(f"[UPOZORENJE] Preskočeno {preskoceno} primera (različita dužina "
                  f"tiny/teacher tokenizacije).")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        try:
            audio, sr = sf.read(resolve_audio_path(item["path"]))
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        except Exception as e:
            print(f"[UPOZORENJE] Greška pri učitavanju {item['path']}: {e}")
            audio = np.zeros(16000)

        # Dva mel-spektrograma iz ISTOG audija:
        #   - učenik (tiny)  -> 80 mel kanala
        #   - učitelj (v3)   -> 128 mel kanala
        feat_student = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        feat_teacher = teacher_processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        return {
            "input_features": torch.tensor(feat_student),           # [80, 3000]
            "teacher_input_features": torch.tensor(feat_teacher),   # [128, 3000]
            "labels": item["labels"],
            "teacher_labels": item["teacher_labels"],
        }


@dataclass
class OnlineDistillCollator:
    processor: Any
    teacher_processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Audio karakteristike učenika (80 mel).
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Audio karakteristike učitelja (128 mel) — pad v3 ekstraktorom.
        teacher_input_features = [{"input_features": f["teacher_input_features"]} for f in features]
        teacher_batch = self.teacher_processor.feature_extractor.pad(teacher_input_features, return_tensors="pt")
        batch["teacher_input_features"] = teacher_batch["input_features"]

        # Tiny labele (-100 na pad pozicijama) — za učenika i CE.
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        batch["labels"] = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), IGNORE_INDEX
        )

        # v3 labele (-100 na pad) — za teacher-forcing učitelja.
        tlabel_features = [{"input_ids": f["teacher_labels"]} for f in features]
        tlabels_batch = self.teacher_processor.tokenizer.pad(tlabel_features, return_tensors="pt")
        batch["teacher_labels"] = tlabels_batch["input_ids"].masked_fill(
            tlabels_batch.attention_mask.ne(1), IGNORE_INDEX
        )
        return batch


# =====================================================================
#  ONLINE TRAINER (učitelj forward unutar compute_loss)
# =====================================================================

class OnlineDistillTrainer(Seq2SeqTrainer):
    """Prima učitelja i aligner kao reference; računa hibridni loss u letu."""

    def __init__(self, teacher_model, logit_aligner, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.logit_aligner = logit_aligner

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        teacher_labels = inputs.pop("teacher_labels")
        teacher_input_features = inputs.pop("teacher_input_features")  # 128 mel za v3
        labels = inputs["labels"]

        # 1) UČITELJ forward (zamrznut, bez gradijenata), u njegovom token-prostoru.
        #    Koristi NJEGOVE audio karakteristike (128 mel kanala).
        with torch.no_grad():
            t_input = teacher_input_features.to(self.teacher_model.dtype)
            t_out = self.teacher_model(input_features=t_input, labels=teacher_labels)
            teacher_logits = self.logit_aligner(t_out.logits)   # [B, L, 51865] (tiny prostor)

        # 2) UČENIK forward; HF interno računa CE (maskira -100).
        outputs = model(**inputs)
        ce_loss = outputs.loss
        student_logits = outputs.logits                          # [B, L, 51865]

        # 3) Hibridni gubitak: alpha*CE + (1-alpha)*T^2*KL (PUN KL nad vokabularom).
        loss, l_ce, l_kl = combined_distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
            ce_loss=ce_loss,
            alpha=ALPHA,
            temperature=TEMPERATURE,
        )

        if self.state.global_step % 25 == 0:
            print(f"[step {self.state.global_step}] "
                  f"L_total={loss.item():.4f} | CE={l_ce.item():.4f} | KL={l_kl.item():.4f}")

        return (loss, outputs) if return_outputs else loss


# =====================================================================
#  GLAVNA RUTINA
# =====================================================================

def main():
    print("Učitavam podatke...")
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")
    train_ds = OnlineDistillDataset(Xtr, ytr)
    val_ds = OnlineDistillDataset(Xva, yva)
    print(f"Trening: {len(train_ds)} | Validacija: {len(val_ds)}")

    collator = OnlineDistillCollator(processor=processor, teacher_processor=teacher_processor)

    # --- UČITELJ (v3): fp16, zamrznut, eval ---
    print(f"Učitavam učitelja: {TEACHER_MODEL_ID}...")
    teacher = WhisperForConditionalGeneration.from_pretrained(
        TEACHER_MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad = False

    # Aligner v3 -> tiny (izbacuje yue, remap po imenu).
    aligner = build_logit_aligner(TEACHER_MODEL_ID)

    # --- UČENIK (tiny) ---
    print(f"Učitavam učenika: {STUDENT_MODEL_ID}...")
    student = WhisperForConditionalGeneration.from_pretrained(STUDENT_MODEL_ID)
    student.config.forced_decoder_ids = None
    student.config.suppress_tokens = []
    student.config.use_cache = False

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_steps=100,
        num_train_epochs=NUM_EPOCHS,
        fp16=(device == "cuda"),
        dataloader_num_workers=NUM_WORKERS,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        report_to=["none"],
        remove_unused_columns=False,   # OBAVEZNO: čuva teacher_labels u batch-u
        label_names=["labels"],
    )

    trainer = OnlineDistillTrainer(
        teacher_model=teacher,
        logit_aligner=aligner,
        model=student,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=processor.feature_extractor,
    )

    print("Počinje ONLINE destilacija (učitelj v3 -> učenik tiny)...")
    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Gotovo! Destilovani model sačuvan u: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
