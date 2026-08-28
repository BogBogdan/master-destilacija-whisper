from pathlib import Path
import json
import wave

def get_wav_duration(file_path):
    try:
        with wave.open(str(file_path), 'r') as audio_file:
            frames = audio_file.getnframes()
            rate = audio_file.getframerate()
            return frames / float(rate)
    except Exception as e:
        print(f"Greška pri čitanju WAV fajla {file_path.name}: {e}")
        return 0
    

if __name__ == "__main__":
    
    folder_path = Path("./../datasets/dataset_visak_uzorci") # ili dataset ili dataset_final

    mapa_oblasti = {}
    count_json = 0
    count_wav = 0
    total_duration = 0
    duzi = 0

    opseg_1_5 = 0
    opseg_5_15 = 0
    opseg_15_30 = 0
    opseg_preko_30 = 0
    opseg_manji_od_1 = 0 

    for file in folder_path.iterdir():
        if file.suffix == ".json":
            count_json += 1
        #     try:
        #         with open(file, "r", encoding="UTF-8") as f:
        #             data = json.load(f)
                    
        #             path = data.get("audio_path", "Nepoznat_audio_path")
        #             mapa_oblasti[path] = mapa_oblasti.get(path, 0) + 1
                   
        #             if data.get("kraci_od_30_sekundi") != True:
        #                 duzi += 1

        #     except Exception as e:
        #         print(f"Greška pri čitanju JSON fajla {file.name}: {e}")

        # if file.suffix == ".wav":
        #     count_wav += 1
        #     duration = get_wav_duration(file)
        #     total_duration += duration
            
        #     if 1 <= duration < 5:
        #         opseg_1_5 += 1
        #     elif 5 <= duration < 15:
        #         opseg_5_15 += 1
        #     elif 15 <= duration <= 30:
        #         opseg_15_30 += 1
        #     elif duration > 30:
        #         opseg_preko_30 += 1
        #     else:
        #         opseg_manji_od_1 += 1
        
    
    print(f"Ukupan broj je: json {count_json}, a duzih od 30 (prema JSON-u) je {duzi}, a broj wav je {count_wav}")
    print(f"Totalno trajanje: {total_duration/3600:.2f} sati.")
    print("-" * 50)
    
    print("STATISTIKA PO TRAJANJU WAV FAJLOVA:")
    print(f"  Od 1 do 5 sekundi:   {opseg_1_5} fajlova")
    print(f"  Od 5 do 15 sekundi:  {opseg_5_15} fajlova")
    print(f"  Od 15 do 30 sekundi: {opseg_15_30} fajlova")
    print(f"  Duži od 30 sekundi:  {opseg_preko_30} fajlova")
    if opseg_manji_od_1 > 0:
        print(f"  Kraći od 1 sekunde:  {opseg_manji_od_1} fajlova")
    print("-" * 50)

    print("MAPA:")
    print(mapa_oblasti)