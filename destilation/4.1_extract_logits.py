"""
PROGRAM 1 — Ekstrakcija i čuvanje logita učitelja (Whisper Large)
=================================================================
Pokreće se na JAČOJ mašini (dovoljno VRAM-a za large-v3).

Šta radi:
  1. Učitava dataset (audio putanje + transkripti) iz pickle fajla.
  2. Propušta podatke kroz Whisper Large uz TEACHER-FORCING (prosleđuje labels).
  3. Poravnava vokabular (seče logite na 51865).
  4. Prebacuje logite na CPU u float16 i snima ih na disk, mapirane po
     jedinstvenom ID-ju primera (jedan .safetensors fajl po primeru).

Storage strategija:
  - Jedan fajl po primeru => nema potrebe držati ceo dataset logita u RAM-u.
  - Uz logite snimamo i `labels` (token ID-jevi), tako da Program 2 ima
    garantovano poravnatu sekvencu (ista dužina, isti tokeni).
  - Manifest (pickle) mapira: idx -> {audio_path, sentence, seq_len, logits_file}.
"""

import os
import sys
import types
import pickle

import numpy as np
import torch
import soundfile as sf
from torch.utils.data import DataLoader
from safetensors.torch import save_file
from transformers import WhisperForConditionalGeneration

# Patch za Windows (Whisper/soundfile lanac ponekad importuje ove module).
sys.modules["aifc"] = types.ModuleType("aifc")
sys.modules["sunau"] = types.ModuleType("sunau")
sys.modules["chunk"] = types.ModuleType("chunk")

from distill_utils import (
    TEACHER_MODEL_ID, PKL_DATASET_PATH, LOGITS_DIR, STUDENT_VOCAB_SIZE,
    IGNORE_INDEX, TOP_K, TEMPERATURE, build_processor, build_logit_aligner,
)

# --- Lokalna podešavanja Programa 1 ---
SPLIT = "train"            # koji split obrađujemo ("train", "val", ...)
EXTRACT_BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 16))     # veći batch za maksimalan GPU iskorišćenje
MAX_TOKENS = 445           # Whisper max kontekst dekodera je 448
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 4))            # paralelno učitavanje audija na CPU

device = "cuda" if torch.cuda.is_available() else "cpu"

# Procesor UČENIKA (tiny tokenizer + srpski) — deljen sa Programom 2.
# Njime SNIMAMO labele (Program 2 radi u tiny prostoru tokena).
processor = build_processor()

# Procesor UČITELJA (npr. large-v3 + srpski).
# Njime tokenizujemo labele KOJE ŠALJEMO UČITELJU za teacher-forcing, da prefiks
# specijalnih tokena (<|transcribe|>, <|notimestamps|>...) bude tačan za učitelja.
# Kod large-v3 su ti tokeni pomereni za 1 u odnosu na tiny (zbog <|yue|>).
teacher_processor = build_processor(TEACHER_MODEL_ID)


# =====================================================================
#  UČITAVANJE PODATAKA
# =====================================================================

def load_split(split: str):
    """Učitava (putanje, recenice) za dati split iz pickle fajla."""
    with open(PKL_DATASET_PATH, "rb") as f:
        podaci = pickle.load(f)

    mapping = {
        "train": ("X_train", "y_train"),
        "val":   ("X_val",   "y_val"),
        "test":  ("X_test",  "y_test"),
    }
    xk, yk = mapping[split]
    return podaci[xk], podaci[yk]


MANIFEST_PATH = os.environ.get("MANIFEST_PATH", None)
SPEC_MAP = {}
if MANIFEST_PATH and os.path.exists(MANIFEST_PATH):
    import json
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                m_item = json.loads(line)
                if m_item.get("spec"):
                    m_uid = m_item.get("uid") or os.path.splitext(os.path.basename(m_item["audio_path"]))[0]
                    SPEC_MAP[m_uid] = m_item["spec"]

class AudioTextDataset(torch.utils.data.Dataset):
    """Vraća (idx, input_features, labels) za jedan primer."""

    def __init__(self, paths, sentences):
        # Tokenizujemo unapred (DVA tokenizera) i filtriramo predugačke uzorke.
        self.items = []
        preskoceno = 0
        for i, (p, s) in enumerate(zip(paths, sentences)):
            student_labels = processor.tokenizer(s).input_ids          # za snimanje
            teacher_labels = teacher_processor.tokenizer(s).input_ids   # za forward učitelja

            # Dužine MORAJU biti iste da bi se pozicije logita i labela poklopile.
            # (tekst je deljen; razlikuju se samo ID-jevi specijalnih tokena.)
            if len(student_labels) != len(teacher_labels):
                preskoceno += 1
                continue
            if len(student_labels) > MAX_TOKENS:
                continue

            self.items.append({
                "idx": i, "path": p, "sentence": s,
                "labels": student_labels,            # snimamo (tiny prostor)
                "teacher_labels": teacher_labels,    # šaljemo učitelju
            })

        if preskoceno:
            print(f"[UPOZORENJE] Preskočeno {preskoceno} primera (različita dužina "
                  f"tiny/teacher tokenizacije).")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        # Učitavanje i resampling audija na 16 kHz (razrešavanje Windows slash-eva ako smo na Linuxu).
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
        item_uid = os.path.splitext(os.path.basename(item["path"]))[0]
        if item_uid in SPEC_MAP:
            try:
                sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "final_error_relearning")))
                import common as c
                feat = c.primeni_spec(feat, SPEC_MAP[item_uid])
            except Exception:
                pass
        return {
            "idx": item["idx"],
            "sentence": item["sentence"],
            "path": item["path"],
            "input_features": torch.tensor(feat),
            "labels": item["labels"],                  # tiny prostor (snimamo)
            "teacher_labels": item["teacher_labels"],  # učiteljev prostor (forward)
        }


def collate(features):
    """Padding audio karakteristika i OBA seta labela za batch teacher-forcing-a."""
    input_features = [{"input_features": f["input_features"]} for f in features]
    batch = teacher_processor.feature_extractor.pad(input_features, return_tensors="pt")

    # Labele za SNIMANJE (tiny prostor).
    label_features = [{"input_ids": f["labels"]} for f in features]
    labels_batch = processor.tokenizer.pad(label_features, return_tensors="pt")

    # Labele za FORWARD UČITELJA (učiteljev prostor) — pad učiteljevim tokenizerom.
    teacher_label_features = [{"input_ids": f["teacher_labels"]} for f in features]
    teacher_labels_batch = teacher_processor.tokenizer.pad(teacher_label_features, return_tensors="pt")

    # Prave dužine (bez pada) -> da kasnije isečemo logite po primeru.
    # Iste su za oba seta (proverili smo jednakost dužina pri učitavanju).
    true_lengths = labels_batch.attention_mask.sum(dim=1).tolist()

    batch["labels"] = labels_batch["input_ids"]                   # bez -100, snimamo prave ID-jeve
    # Učitelju treba -100 na pad pozicijama da bi teacher-forcing radio ispravno.
    teacher_labels = teacher_labels_batch["input_ids"].masked_fill(
        teacher_labels_batch.attention_mask.ne(1), IGNORE_INDEX
    )
    batch["teacher_labels"] = teacher_labels
    batch["true_lengths"] = torch.tensor(true_lengths)
    batch["idx"] = torch.tensor([f["idx"] for f in features])
    batch["sentence"] = [f["sentence"] for f in features]
    batch["path"] = [f["path"] for f in features]
    return batch


# =====================================================================
#  GLAVNA RUTINA
# =====================================================================

LOGITS_DIR_ALL = os.environ.get("LOGITS_DIR_ALL", os.path.join(os.path.dirname(__file__), "..", "final_error_relearning", "podaci", "logiti", "bazen"))

def main():
    print(f"Učitavam split '{SPLIT}' iz: {PKL_DATASET_PATH}")
    paths, sentences = load_split(SPLIT)
    dataset = AudioTextDataset(paths, sentences)
    print(f"Broj primera (posle filtriranja > {MAX_TOKENS} tokena): {len(dataset)}")

    out_dir = os.path.join(LOGITS_DIR, SPLIT) if not LOGITS_DIR.endswith(SPLIT) else LOGITS_DIR
    os.makedirs(out_dir, exist_ok=True)

    manifest = {}
    n_fast = 0
    import shutil

    for item in dataset.items:
        i = item["idx"]
        path = item["path"]
        uid = os.path.splitext(os.path.basename(str(path).replace("\\", "/")))[0]
        out_file = os.path.join(out_dir, f"{i}.safetensors")

        if os.path.exists(out_file):
            manifest[i] = {
                "audio_path": path,
                "sentence": item["sentence"],
                "seq_len": len(item["labels"]),
                "logits_file": out_file,
            }
            continue

        pre_file = os.path.join(LOGITS_DIR_ALL, f"{uid}.safetensors")
        if os.path.exists(pre_file):
            shutil.copyfile(pre_file, out_file)
            manifest[i] = {
                "audio_path": path,
                "sentence": item["sentence"],
                "seq_len": len(item["labels"]),
                "logits_file": out_file,
            }
            n_fast += 1

    if n_fast > 0:
        print(f"⚡ BRZI REŽIM: Iskopirano {n_fast} pre-izvučenih logita iz bazena ({LOGITS_DIR_ALL})!")

    if len(manifest) == len(dataset):
        manifest_path = os.path.join(LOGITS_DIR, f"{SPLIT}_manifest.pkl")
        if not os.path.exists(os.path.dirname(manifest_path)):
            os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "wb") as f:
            pickle.dump(manifest, f)
        print(f"\nGotovo (100% pre-izvučeno)! Snimljeno {len(manifest)} primera u: {out_dir}")
        print(f"Manifest: {manifest_path}")
        return

    loader = DataLoader(
        dataset,
        batch_size=EXTRACT_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
    )

    # Učitelj: eval mod, zamrznut, fp16 na GPU radi brzine/VRAM-a.
    print(f"Učitavam učitelja: {TEACHER_MODEL_ID} (ovo može potrajati)...")
    teacher = WhisperForConditionalGeneration.from_pretrained(
        TEACHER_MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad = False

    # Poravnanje vokabulara po imenu tokena (uklanja <|yue|>, ostalo vraća na mesto).
    align = build_logit_aligner(TEACHER_MODEL_ID)

    processed = 0

    # Statistika pokrivenosti: koliko % verovatnoće (na T=1) hvata top-K.
    coverage_sum = 0.0
    coverage_count = 0

    for batch in loader:
        idxs = batch["idx"].tolist()
        true_lengths = batch["true_lengths"].tolist()

        # Preskoči primere koji su već snimljeni (omogućava nastavak posla).
        if all(os.path.exists(os.path.join(out_dir, f"{i}.safetensors")) for i in idxs):
            for j, i in enumerate(idxs):
                manifest[i] = {
                    "audio_path": batch["path"][j],
                    "sentence": batch["sentence"][j],
                    "seq_len": true_lengths[j],
                    "logits_file": os.path.join(out_dir, f"{i}.safetensors"),
                }
            processed += len(idxs)
            continue

        input_features = batch["input_features"].to(device)
        labels = batch["labels"].to(device)                  # tiny prostor — SNIMAMO ih
        teacher_labels = batch["teacher_labels"].to(device)  # učiteljev prostor — za FORWARD
        if device == "cuda":
            input_features = input_features.half()

        # TEACHER-FORCING: učitelju šaljemo NJEGOVE labele (tačni specijalni tokeni).
        with torch.no_grad():
            outputs = teacher(input_features=input_features, labels=teacher_labels)
            logits = outputs.logits  # [B, L, V_teacher]

        # Poravnanje vokabulara: 51866 -> 51865 (remap po imenu tokena, yue se izbacuje).
        logits = align(logits)                               # [B, L, 51865]

        # --- TOP-K izdvajanje (umesto celog vektora) ---
        # Top-K nad logitima == top-K nad verovatnoćama (softmax je monoton).
        topk_values, topk_indices = torch.topk(logits.float(), TOP_K, dim=-1)  # [B, L, K]

        # Merenje pokrivenosti na STVARNOJ temperaturi T (bitno: na visokom T
        # raspodela je ravnija pa top-K hvata MANJE mase — zato merimo baš na T).
        probs = torch.softmax(logits.float() / TEMPERATURE, dim=-1)   # [B, L, V]
        topk_probs = torch.gather(probs, -1, topk_indices)           # [B, L, K]
        coverage = topk_probs.sum(dim=-1)                            # [B, L]

        # Na CPU; vrednosti fp16, indeksi int32 (51865 < 2^31).
        topk_values = topk_values.detach().to("cpu").to(torch.float16)
        topk_indices = topk_indices.detach().to("cpu").to(torch.int32)
        coverage = coverage.detach().to("cpu")
        labels_cpu = labels.detach().to("cpu")

        # Snimanje po primeru, isečeno na pravu dužinu (bez pada).
        for j, i in enumerate(idxs):
            L = true_lengths[j]
            ex_values = topk_values[j, :L].contiguous()              # [L, K] fp16
            ex_indices = topk_indices[j, :L].contiguous()            # [L, K] int32
            ex_labels = labels_cpu[j, :L].contiguous().to(torch.int64)  # [L]

            # Akumulacija pokrivenosti samo po stvarnim (ne-pad) pozicijama.
            coverage_sum += coverage[j, :L].sum().item()
            coverage_count += L

            fpath = os.path.join(out_dir, f"{i}.safetensors")
            save_file({
                "topk_values": ex_values,
                "topk_indices": ex_indices,
                "labels": ex_labels,
            }, fpath)

            manifest[i] = {
                "audio_path": batch["path"][j],
                "sentence": batch["sentence"][j],
                "seq_len": L,
                "logits_file": fpath,
            }

        processed += len(idxs)
        if processed % 50 < EXTRACT_BATCH_SIZE:
            print(f"  Obrađeno {processed}/{len(dataset)} primera...")

    # Snimanje manifesta (mapa idx -> metapodaci).
    manifest_path = os.path.join(LOGITS_DIR, f"{SPLIT}_manifest.pkl")
    with open(manifest_path, "wb") as f:
        pickle.dump(manifest, f)

    print(f"\nGotovo! Snimljeno {len(manifest)} primera u: {out_dir}")
    print(f"Manifest: {manifest_path}")

    # Izveštaj o pokrivenosti top-K (provera da li je K dovoljno).
    if coverage_count > 0:
        avg_cov = 100.0 * coverage_sum / coverage_count
        print(f"\nProsečna pokrivenost top-{TOP_K} na T={TEMPERATURE}: "
              f"{avg_cov:.3f}% verovatnoće po tokenu.")
        if avg_cov < 95.0:
            print(f"  [PAŽNJA] Pokrivenost je niska! Top-{TOP_K} odbacuje previše mase.")
            print(f"  Smanji TEMPERATURE (npr. na 1.0) ILI povećaj TOP_K, pa ponovi.")
        else:
            print(f"  OK — top-{TOP_K} hvata praktično svu masu na ovoj temperaturi.")


if __name__ == "__main__":
    main()
