"""
diag.py — brza dijagnostika destilovanog modela (5 primera REF vs HYP)
Transkribuje 5 test fajlova direktno (model.generate) i ispisuje
tačan tekst (REF) naspram predikcije modela (HYP).
"""
import os
import pickle
import torch
import soundfile as sf
import numpy as np
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = "/home/ec2-user/data/serbian-stt/serbian_multi_dataset/datasets/dataset_final"
PKL = "/home/ec2-user/data/serbian-stt/serbian_multi_dataset/pickle/finalna_data_split.pkl"
MODEL = "./whisper-tiny-distilled-serbian"

d = pickle.load(open(PKL, "rb"))
proc = WhisperProcessor.from_pretrained(MODEL, language="serbian", task="transcribe")
m = WhisperForConditionalGeneration.from_pretrained(MODEL).to("cuda").eval()
forced = proc.get_decoder_prompt_ids(language="serbian", task="transcribe")

for i in range(5):
    p = os.path.join(ROOT, os.path.basename(d["X_test"][i].replace("\\", "/")))
    a, sr = sf.read(p)
    if a.ndim > 1:
        a = a.mean(axis=1)
    f = proc.feature_extractor(a, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    with torch.no_grad():
        ids = m.generate(f, forced_decoder_ids=forced, max_new_tokens=200)
    hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    print("REF:", d["y_test"][i][:90])
    print("HYP:", hyp[:90])
    print("---")
