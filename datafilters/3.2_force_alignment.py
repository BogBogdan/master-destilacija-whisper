import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import pickle
import sys
from torch.utils.data import Dataset, DataLoader
import soundfile

class AlignmentDataset(Dataset):
    def __init__(self, parovi, processor):
        self.parovi = parovi
        self.processor = processor
    
    def __len__(self): 
        return len(self.parovi)
    
    def __getitem__(self, idx):
        audio_path, tekst = self.parovi[idx]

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

        # 3. Bezbednosna provera dužine (manje od 0.1 sekunde preskače)
        if waveform.shape[0] < 1600:
            return self.__getitem__((idx + 1) % len(self))

        # Dodajemo dimenziju kanala natrag za resample
        waveform = waveform.unsqueeze(0)
        
        # 4. Resample na 16kHz ako je potrebno
        if orig_sr != 16000:
            waveform = torchaudio.functional.resample(waveform, orig_freq=orig_sr, new_freq=16000)
            
        # 5. Procesiranje zvuka kroz Wav2Vec2Processor
        inputs = self.processor(waveform.squeeze(0), sampling_rate=16000, return_tensors="pt")
        input_values = inputs.input_values[0] # Izbacujemo batch dimenziju
        
        # 6. Tokenizacija teksta u ID-eve (brojeve) za forced alignment
        # 6. Moderna tokenizacija teksta bez as_target_processor()
        target_ids = self.processor.tokenizer(tekst).input_ids
        targets_tensor = torch.tensor(target_ids, dtype=torch.long)
        
        # POPRAVKA: Izbacujemo indeks 0 (blank token) koji ruši torchaudio.functional.forced_align
        targets_tensor = targets_tensor[targets_tensor != 0]
        
        # Vraćamo tačno 4 elementa koje tvoja petlja na liniji 93 očekuje da raspakuje
        return input_values, targets_tensor, tekst, audio_path  
if __name__ == '__main__':    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_id = "./../models/wav2vec2-xls-r-juznevesti-sr"
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
    model.eval()

    # Otvaranje fajla u "rb" modu (Read Binary)
    with open("./../results/data_unseen_and_extra_3.1_stratifikacija_sacuvaj_druge_nizove.pkl", "rb") as f:
        podaci = pickle.load(f)

    X_train = podaci["X_test_unseen"]
    X_val = podaci["X_train_extra"]

    y_train = podaci["y_test_unseen"]
    y_val = podaci["y_train_extra"]

    X_train_n_val = X_train + X_val
    y_train_n_val = y_train + y_val

    if len(X_train_n_val) != len(y_train_n_val):
        print("GRESKA: input i output nisu iste duzine")
        sys.exit(1)
        
    dataset = AlignmentDataset(list(zip(X_train_n_val, y_train_n_val)), processor)

    print("Model je uspesno spreman za alignment!")
    dataloader = DataLoader(dataset, batch_size=1, num_workers=6) 

    max_d = 0
    min_d = 1000000
    sum_svih = 0
    brojac = 0
    with open("./../results/all_results_3.2_force_alignment.txt", "a", encoding="UTF-8") as fw:
        for input_values, targets_list, tekst, audio_path in dataloader:    

            inputs = {"input_values": input_values.to(device)}
            brojac=brojac+1
        
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits

            # 5. Priprema logita za alignment
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

            # Dodajemo lažnu batch dimenziju i za tekst da postane [1, Dužina_Teksta]
            targets_not_cpu = targets_list.to(device).view(1, -1).long()
                
            # PROVERA (da budemo sigurni šta šaljemo)
            if targets_not_cpu.dim() != 2:
                raise ValueError(f"Targets moraju biti 2D! Trenutni oblik: {targets_not_cpu.shape}")
            # 6. Pokretanje alignment-a
            if targets_not_cpu.numel() == 0:
                with open("./../results/errors/error_alingment_empty_3.2_force_alignment.txt", "a",encoding="UTF-8") as ef:
                    ef.write(f"Greška: Prazan target | Tekst: {tekst} audio path {str(audio_path)}\n")
                continue

            audio_len = log_probs.shape[1]
            text_len = targets_not_cpu.shape[1]

            if text_len >= audio_len:
                with open("./../results/errors/error_alignment_too_long_3.2_force_alignment.txt.txt", "a", encoding="UTF-8") as ef:
                    ef.write(f"Greška: Tekst predugačak! Audio koraci: {audio_len}, Tekst tokeni: {text_len} za {str(audio_path)}\n")
                continue

            try:
                alignment_result = torchaudio.functional.forced_align(log_probs, targets_not_cpu)
                alignment_path = alignment_result.path
                alignment_scores = alignment_result.scores

            except RuntimeError as e:
                # Ako je greška do CTC dužine, upiši u fajl i nastavi dalje (skip)
                if "targets length is too long" in str(e):
                    with open("error_alignment.txt", "a", encoding="UTF-8") as ef:
                        ef.write(f"Greška: CTC predugačak target za {str(audio_path[0])} | {str(e)}\n")
                    continue
                else:
                    raise e
            except AttributeError:
                alignment_scores, alignment_path = torchaudio.functional.forced_align(log_probs, targets_not_cpu)

            # 7. Evaluacija skora bez eksponencijalne eksplozije
            prosecan_log_prob = alignment_scores.sum().item() / len(alignment_path[0])

            if max_d<prosecan_log_prob: max_d = prosecan_log_prob
            if min_d>prosecan_log_prob: min_d = prosecan_log_prob
            sum_svih = sum_svih + prosecan_log_prob
            
            string_wr = ""

            #print(f"\n--- REZULTAT FORCED ALIGNMENT-A ---")
            string_wr = string_wr + "\n--- REZULTAT FORCED ALIGNMENT-A ---"
            print(f"Sirovi prosečni alignment skor: {prosecan_log_prob:.4f}")
            string_wr = string_wr + "\n Sirovi prosečni alignment skor: "+ str(prosecan_log_prob)+ " za " + str(audio_path)
            print(f"Obradjeno je {brojac} / {len(dataloader)}")
            if prosecan_log_prob > 10.0:
                print("✅ ODLIČAN ALIGNMENT (Uzorak je čist)")
                string_wr = string_wr + "\nODLIČAN ALIGNMENT (Uzorak je čist)"
            elif prosecan_log_prob > 5.0:
                print("⚠️ PRIHVATLJIV ALIGNMENT (Ima šuma ili odstupanja)")
                string_wr = string_wr + "\nPRIHVATLJIV ALIGNMENT (Ima šuma ili odstupanja)"
            else:
                print("❌ LOŠ ALIGNMENT (Škart, izbaci iz dataseta)")
                string_wr = string_wr + "\nLOŠ ALIGNMENT (Škart, izbaci iz dataseta)"

        
            fw.write(string_wr)


    print(f"Minimalni element je {min_d}")
    print(f"Maksimalan element je {max_d}")
    print(f"Prosecna vrednost je {sum_svih/len(dataloader)}")
