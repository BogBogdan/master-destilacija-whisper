"""
PROGRAM 2 — Trening i destilacija (Whisper Tiny - učenik)
=========================================================
Pokreće se na MANJOJ mašini.

Šta radi:
  1. Učitava Whisper Tiny (učenik).
  2. Custom Dataset za svaki idx vraća:
        - input_features (iz audija),
        - labels (tokenizovan transkript),
        - teacher_logits (float16 sa diska -> nazad u float32 za loss).
  3. Custom Seq2SeqTrainer override-uje compute_loss i primenjuje hibridni
     gubitak:  L_total = alpha * CE  +  (1 - alpha) * T^2 * KL.

Specijalni tokeni za srpski (<|startoftranscript|><|sr|><|transcribe|>) dolaze
automatski iz tokenizera (language="serbian", task="transcribe"), a loss se
maskira na -100 (pad) pozicijama.

U petlji ponovnog ucenja na greskama svaka runda mora da nastavi od modela
prethodne, pa se polazni model zadaje sa --od-modela:

  runda 1:  --od-modela ./whisper-tiny-distilled-serbian
  runda N:  --od-modela ../final_error_relearning/podaci/model_runda<N-1>

Bez tog argumenta krece se od praznog openai/whisper-tiny. Tokenizer ostaje tiny
u svakom slucaju, jer su labele u snimljenim logitima njime tokenizovane.
"""

import argparse
import json
import os
import sys
import types
import pickle

import numpy as np
import torch
import soundfile as sf
from dataclasses import dataclass
from typing import Any, Dict, List
from safetensors.torch import load_file
from transformers import (
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# Patch za Windows.
sys.modules["aifc"] = types.ModuleType("aifc")
sys.modules["sunau"] = types.ModuleType("sunau")
sys.modules["chunk"] = types.ModuleType("chunk")

from distill_utils import (
    STUDENT_MODEL_ID, LOGITS_DIR, OUTPUT_DIR, ALPHA, TEMPERATURE,
    IGNORE_INDEX, TOP_K, build_processor, combined_distillation_loss_topk,
)

# --- Lokalna podešavanja Programa 2 ---
TRAIN_SPLIT = "train"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Procesor — ISTI kao u Programu 1 (tiny tokenizer + srpski).
processor = build_processor()


# =====================================================================
#  CUSTOM DATASET (audio + labele + logiti učitelja sa diska)
# =====================================================================

class DistillationDataset(torch.utils.data.Dataset):
    """
    Za svaki indeks vraća input_features, labels i teacher_logits.
    Logiti se učitavaju lenjo (po pristupu), pa ne pune RAM.
    """

    def __init__(self, manifest_path: str):
        with open(manifest_path, "rb") as f:
            manifest = pickle.load(f)
        # Sortiramo po idx radi determinizma.
        self.entries = [manifest[k] for k in sorted(manifest.keys())]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        entry = self.entries[i]

        # 1) Audio -> input_features.
        try:
            audio, sr = sf.read(entry["audio_path"])
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        except Exception as e:
            print(f"[UPOZORENJE] Greška pri učitavanju {entry['audio_path']}: {e}")
            audio = np.zeros(16000)

        feat = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]

        # 2) Top-K logiti + indeksi + labele učitelja sa diska.
        data = load_file(entry["logits_file"])
        topk_values = data["topk_values"].to(torch.float32)   # [L, K] (fp16 -> fp32)
        topk_indices = data["topk_indices"].to(torch.long)    # [L, K]
        labels = data["labels"].tolist()                      # ISTE labele kao pri ekstrakciji

        return {
            "input_features": torch.tensor(feat),
            "labels": labels,
            "topk_values": topk_values,
            "topk_indices": topk_indices,
        }


# =====================================================================
#  DATA COLLATOR (padding + padding logita učitelja)
# =====================================================================

@dataclass
class DistillDataCollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # --- Audio karakteristike ---
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # --- Labele (sa -100 maskom na pad pozicijama) ---
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), IGNORE_INDEX
        )
        batch["labels"] = labels

        # --- Top-K logiti/indeksi učitelja: pad do max dužine labela u batch-u ---
        B, L_max = labels.shape
        K = features[0]["topk_values"].shape[-1]
        topk_values = torch.zeros((B, L_max, K), dtype=torch.float32)
        topk_indices = torch.zeros((B, L_max, K), dtype=torch.long)
        for i, f in enumerate(features):
            tv, ti = f["topk_values"], f["topk_indices"]
            L = min(tv.shape[0], L_max)         # sigurnosno poravnanje dužina
            topk_values[i, :L] = tv[:L]
            topk_indices[i, :L] = ti[:L]
        # Pad pozicije ionako maskira KL preko labels == -100.
        batch["topk_values"] = topk_values
        batch["topk_indices"] = topk_indices
        return batch


# =====================================================================
#  CUSTOM TRAINER (override compute_loss)
# =====================================================================

class DistillationTrainer(Seq2SeqTrainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Izdvajamo top-K logite/indekse učitelja PRE poziva modela (model ih ne očekuje).
        topk_values = inputs.pop("topk_values")
        topk_indices = inputs.pop("topk_indices")
        labels = inputs["labels"]

        # Forward učenika; HF interno računa CE loss (maskira -100).
        outputs = model(**inputs)
        ce_loss = outputs.loss
        student_logits = outputs.logits          # [B, L, V]

        # Hibridni gubitak: alpha*CE + (1-alpha)*T^2*KL (KL nad top-K učitelja).
        loss, l_ce, l_kl = combined_distillation_loss_topk(
            student_logits=student_logits,
            teacher_topk_values=topk_values,
            teacher_topk_indices=topk_indices,
            labels=labels,
            ce_loss=ce_loss,
            alpha=ALPHA,
            temperature=TEMPERATURE,
        )

        # Povremeno logovanje komponenti gubitka.
        if self.state.global_step % 25 == 0:
            print(f"[step {self.state.global_step}] "
                  f"L_total={loss.item():.4f} | CE={l_ce.item():.4f} | KL={l_kl.item():.4f}")

        return (loss, outputs) if return_outputs else loss


# =====================================================================
#  GLAVNA RUTINA
# =====================================================================

def parsiraj_argumente():
    ap = argparse.ArgumentParser(description="Destilacija Whisper Tiny (učenik)")
    ap.add_argument("--od-modela", dest="od_modela", default=None,
                    help="model od kog krece trening (folder prethodne runde)")
    ap.add_argument("--izlaz", default=None, help="gde se snima (podrazumevano $OUTPUT_DIR)")
    ap.add_argument("--logiti", default=None, help="folder sa logitima ($LOGITS_DIR)")
    ap.add_argument("--epohe", type=int, default=None, help="podrazumevano $EPOCHS ili 2")
    ap.add_argument("--batch", type=int, default=8, help="manje za vece ucenike (small, medium)")
    ap.add_argument("--akumulacija", type=int, default=2, help="efektivna serija = batch * ovo")
    ap.add_argument("--bez-cekpointa", dest="bez_cekpointa", action="store_true",
                    help="ne snimaj po epohama, samo konacni model (stedi disk)")
    args = ap.parse_args()

    # STUDENT_MODEL_DIR se cita zato sto to ime stoji u README-u
    # final_error_relearning, a ranije ga je citao samo config.py.
    args.od_modela = (args.od_modela
                      or os.environ.get("STUDENT_MODEL_ID")
                      or os.environ.get("STUDENT_MODEL_DIR")
                      or "openai/whisper-tiny")
    args.izlaz = args.izlaz or OUTPUT_DIR
    args.logiti = args.logiti or LOGITS_DIR
    args.epohe = args.epohe if args.epohe is not None else int(os.environ.get("EPOCHS", 2))
    return args


def main():
    args = parsiraj_argumente()

    manifest_path = os.path.join(args.logiti, f"{TRAIN_SPLIT}_manifest.pkl")
    print(f"Učitavam manifest logita: {manifest_path}")
    train_ds = DistillationDataset(manifest_path)
    print(f"Broj primera za trening: {len(train_ds)}")

    data_collator = DistillDataCollator(processor=processor)

    print(f"Krecem od: {args.od_modela}")
    print(f"Snimam u:  {args.izlaz}   ({args.epohe} epohe, "
          f"serija {args.batch}x{args.akumulacija})")
    if args.od_modela == "openai/whisper-tiny":
        print("[PAŽNJA] Polazni model je prazan whisper-tiny — ovaj trening ne "
              "nastavlja prethodnu rundu.")
    # HF identifikator je oblika "organizacija/model" — putanja pocinje / . ~ ili slovom diska.
    elif (args.od_modela.startswith(("/", ".", "~")) or os.path.splitdrive(args.od_modela)[0]) \
            and not os.path.isdir(os.path.expanduser(args.od_modela)):
        print(f"[GREŠKA] Folder ne postoji: {args.od_modela}")
        return

    model = WhisperForConditionalGeneration.from_pretrained(args.od_modela)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.izlaz,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.akumulacija,
        learning_rate=1e-4,
        warmup_steps=100,
        num_train_epochs=args.epohe,
        fp16=(device == "cuda"),
        dataloader_num_workers=0,
        logging_steps=25,
        save_strategy="no" if args.bez_cekpointa else "epoch",
        report_to=["none"],
        remove_unused_columns=False,   # OBAVEZNO: čuva teacher_logits u batch-u
        label_names=["labels"],
    )

    trainer = DistillationTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )

    print("Počinje destilacija (Tiny uči od Large logita)...")
    trainer.train()

    trainer.save_model(args.izlaz)
    processor.save_pretrained(args.izlaz)

    # Trag odakle je model potekao, da se kasnije zna da li se lanac rundi drzao.
    with open(os.path.join(args.izlaz, "poreklo.json"), "w", encoding="utf-8") as f:
        json.dump({"od_modela": args.od_modela, "logiti": args.logiti,
                   "epoha": args.epohe, "primera": len(train_ds)}, f,
                  ensure_ascii=False, indent=1)

    print(f"Destilacija završena, model je u: {args.izlaz}")


if __name__ == "__main__":
    main()
