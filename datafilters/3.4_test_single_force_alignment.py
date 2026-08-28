import torch
import torchaudio
import soundfile
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')


def align_and_score(audio_path, tekst, model, processor, device):
    # 1. Učitavanje zvuka preko soundfile
    speech, orig_sr = soundfile.read(audio_path)
    waveform = torch.FloatTensor(speech)
    
    # 2. Pretvaranje u mono ako je stereo
    if len(waveform.shape) > 1:
        if waveform.shape[0] < waveform.shape[1]: 
            waveform = waveform[0, :]
        else:
            waveform = waveform[:, 0]
    
    waveform = waveform.squeeze() 
    
    # Dodajemo dimenziju kanala natrag za resample
    waveform = waveform.unsqueeze(0)
    
    # 4. Resample na 16kHz ako je potrebno
    if orig_sr != 16000:
        waveform = torchaudio.functional.resample(waveform, orig_freq=orig_sr, new_freq=16000)
        
    # 5. Procesiranje zvuka kroz Wav2Vec2Processor
    inputs = processor(waveform.squeeze(0), sampling_rate=16000, return_tensors="pt")
    input_values = inputs.input_values.to(device)
    
    # Prolazak kroz model
    with torch.no_grad():
        outputs = model(input_values)
        logits = outputs.logits
        
    # Priprema logita za alignment
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    
    # Tokenizacija teksta
    target_ids = processor.tokenizer(tekst).input_ids
    targets_tensor = torch.tensor(target_ids, dtype=torch.long)
    targets_tensor = targets_tensor[targets_tensor != 0] # Izbacujemo blank token (indeks 0)
    
    targets_not_cpu = targets_tensor.to(device).view(1, -1).long()
    
    audio_len = log_probs.shape[1]
    text_len = targets_not_cpu.shape[1]
    
    if text_len >= audio_len:
        print(f"Greška: Tekst je predugačak za ovaj audio! (Audio koraci: {audio_len}, Tekst tokeni: {text_len})")
        return None
        
    try:
        alignment_result = torchaudio.functional.forced_align(log_probs, targets_not_cpu)
        if isinstance(alignment_result, tuple) and not hasattr(alignment_result, "path"):
            # It's a plain tuple. Let's inspect its components to determine which is path and which is scores.
            elem0 = alignment_result[0]
            elem1 = alignment_result[1]
            print(f"DEBUG: forced_align returned tuple. Elem 0 dtype: {elem0.dtype}, Elem 1 dtype: {elem1.dtype}")
            # The path contains token indices (integers), while scores contain log probabilities (floats).
            if torch.is_floating_point(elem0):
                alignment_scores = elem0
                alignment_path = elem1
            else:
                alignment_path = elem0
                alignment_scores = elem1
        else:
            alignment_path = alignment_result.path
            alignment_scores = alignment_result.scores

        print(f"DEBUG: alignment_path shape: {alignment_path.shape}, sample: {alignment_path[0, :10]}")
        print(f"DEBUG: alignment_scores shape: {alignment_scores.shape}, sample: {alignment_scores[0, :10]}")

        prosecan_log_prob = alignment_scores.sum().item() / len(alignment_path[0])
        return prosecan_log_prob
    except Exception as e:
        print(f"Greška tokom alignment-a: {e}")
        return None

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Koristim uređaj: {device}")

    model_id = "./../models/wav2vec2-xls-r-juznevesti-sr"
    print(f"Učitavam model i procesor iz: {model_id}...")
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
    model.eval()
    
    # Odabir jednog primera iz skupa
    audio_path = "./../datasets/dataset_unikatni/uzorak_0001_031199_deo_0003.wav"
    originalni_tekst = "poštovani gledalci moj uvaženi sagovornik je gospodin bogoljukarić"
    
    # Modifikovani tekst koji nema veze sa ovim audio snimkom i treba da dobije loš skor
    los_tekst = "danas je veoma lep sunčan dan i planiram da idem u dugačku šetnju"
    
    print("\n" + "="*50)
    print(f"Audio fajl: {audio_path}")
    print(f"Originalni tekst: '{originalni_tekst}'")
    print(f"Modifikovani (loš) tekst: '{los_tekst}'")
    print("="*50 + "\n")
    
    # 1. Alignment sa originalnim tekstom
    print("Pokrećem alignment sa originalnim tekstom...")
    skor_original = align_and_score(audio_path, originalni_tekst, model, processor, device)
    if skor_original is not None:
        print(f"Sirovi prosečni alignment skor (original): {skor_original:.4f}")
        if skor_original > 10.0:
            print("✅ ODLIČAN ALIGNMENT (Uzorak je čist)")
        elif skor_original > 5.0:
            print("⚠️ PRIHVATLJIV ALIGNMENT (Ima šuma ili odstupanja)")
        else:
            print("❌ LOŠ ALIGNMENT (Škart, izbaci iz dataseta)")
            
    # 2. Alignment sa modifikovanim (lošim) tekstom
    print("\nPokrećem alignment sa modifikovanim (lošim) tekstom...")
    skor_los = align_and_score(audio_path, los_tekst, model, processor, device)
    if skor_los is not None:
        print(f"Sirovi prosečni alignment skor (loš tekst): {skor_los:.4f}")
        if skor_los > 10.0:
            print("✅ ODLIČAN ALIGNMENT (Neočekivano!)")
        elif skor_los > 5.0:
            print("⚠️ PRIHVATLJIV ALIGNMENT (Neočekivano!)")
        else:
            print("❌ LOŠ ALIGNMENT (Kao što se i očekivalo)")
