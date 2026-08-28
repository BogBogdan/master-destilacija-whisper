"""
test_distilled.py — Testiranje destilovanog Whisper Tiny modela na test skupu
============================================================================
Meri kvalitet na X_test / y_test:
  - WER (Word Error Rate),
  - tačnost po rečima (difflib ratio) — ista formula kao finetuning/4.2_test.py.

Koristi DIREKTNO model.generate (batchovano) umesto HF pipeline-a, jer se
pipeline sa generatorom ponašao nepouzdano (nije stvarno transkribovao).
Optimizovano za GPU: fp16 + batch obrada.
"""

import os
import re
import sys
import types
import pickle
import difflib

import numpy as np
import torch
import soundfile as sf
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.modules["aifc"] = types.ModuleType("aifc")
sys.modules["sunau"] = types.ModuleType("sunau")
sys.modules["chunk"] = types.ModuleType("chunk")

from distill_utils import PKL_DATASET_PATH

# --- Podešavanja ---
MODEL_DIR = "./whisper-tiny-distilled-serbian"
AUDIO_ROOT = "/home/ec2-user/data/serbian-stt/serbian_multi_dataset/datasets/dataset_final"
LIMIT = None        # None = ceo test skup; broj = samo prvih N (za brzu probu)
BATCH_SIZE = 16

device = "cuda" if torch.cuda.is_available() else "cpu"
proc = WhisperProcessor.from_pretrained(MODEL_DIR, language="serbian", task="transcribe")


def resolve_audio_path(p: str) -> str:
    return os.path.join(AUDIO_ROOT, os.path.basename(p.replace("\\", "/")))


# Srpska ćirilica -> latinica (1:1; digrafi lj, nj, dž).
_CYR2LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e",
    "ж": "ž", "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj",
    "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "ћ": "ć", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "č",
    "џ": "dž", "ш": "š",
}


def cyr2lat(tekst: str) -> str:
    """Konvertuje srpsku ćirilicu u latinicu (latinica ostaje netaknuta)."""
    return "".join(_CYR2LAT.get(ch, ch) for ch in tekst)


def ocisti(tekst: str):
    """Latinica + mala slova + bez interpunkcije -> lista reči.
    Transliteracija ćirilice je nužna jer učitelj (large-v3) piše ćirilicom,
    a reference su latinicom — bez ovoga je poređenje besmisleno."""
    t = cyr2lat(str(tekst).lower())
    return re.sub(r"[^\w\s]", "", t).split()


def wer(ref_words, hyp_words):
    """Word Error Rate preko Levenshtein distance na nivou reči."""
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return 1.0 if m > 0 else 0.0
    d = list(range(m + 1))
    for i in range(1, n + 1):
        prev = d[0]
        d[0] = i
        for j in range(1, m + 1):
            tmp = d[j]
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + cost)
            prev = tmp
    return d[m] / n


def ucitaj_audio(path):
    a, sr = sf.read(path)
    if a.ndim > 1:                       # stereo -> mono
        a = a.mean(axis=1)
    if sr != 16000:
        import librosa
        a = librosa.resample(a.astype(np.float32), orig_sr=sr, target_sr=16000)
    return a.astype(np.float32)


def main():
    print(f"Učitavam destilovani model: {MODEL_DIR}")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR).to(device).eval()
    if device == "cuda":
        model = model.half()
    forced = proc.get_decoder_prompt_ids(language="serbian", task="transcribe")

    with open(PKL_DATASET_PATH, "rb") as f:
        d = pickle.load(f)
    putanje, recenice = d["X_test"], d["y_test"]
    if LIMIT:
        putanje, recenice = putanje[:LIMIT], recenice[:LIMIT]

    # Zadrži samo postojeće fajlove (sa pripadajućim tekstom).
    items = [(resolve_audio_path(p), s) for p, s in zip(putanje, recenice)
             if os.path.exists(resolve_audio_path(p))]
    print(f"Test primera (postojećih fajlova): {len(items)}")

    uk_wer = 0.0
    uk_acc = 0.0
    n = 0

    for start in tqdm(range(0, len(items), BATCH_SIZE)):
        batch = items[start:start + BATCH_SIZE]
        feats = [proc.feature_extractor(ucitaj_audio(p), sampling_rate=16000).input_features[0]
                 for p, _ in batch]
        feats = torch.tensor(np.stack(feats)).to(device)
        if device == "cuda":
            feats = feats.half()

        with torch.no_grad():
            ids = model.generate(feats, forced_decoder_ids=forced, max_new_tokens=200)
        hyps = proc.batch_decode(ids, skip_special_tokens=True)

        for (_, ref), hyp in zip(batch, hyps):
            ref_w, hyp_w = ocisti(ref), ocisti(hyp.strip())
            uk_wer += wer(ref_w, hyp_w)
            uk_acc += difflib.SequenceMatcher(None, ref_w, hyp_w).ratio()
            n += 1

    if n:
        print("\n" + "=" * 45)
        print(f"Testirano primera : {n}")
        print(f"Prosečan WER      : {100*uk_wer/n:.2f}%  (manje = bolje)")
        print(f"Tačnost (po reči) : {100*uk_acc/n:.2f}%  (više = bolje)")
        print("=" * 45)


if __name__ == "__main__":
    main()
