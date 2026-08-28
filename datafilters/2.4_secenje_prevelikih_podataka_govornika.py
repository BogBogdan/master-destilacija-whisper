from pathlib import Path
from collections import Counter
from collections import defaultdict
import random

folder_path = Path("./../datasets/dataset_final")

path_govornici = "./../results/speaker_mapping_2.2_grupisanje_uzoraka_po_glasu.txt"
move_to_path = Path("./../datasets/dataset_visak_uzorci")

speaker_counts = Counter()
mapa_fajlova = defaultdict(list)

with open(path_govornici, "r", encoding="UTF-8") as m:
    for line in m:
            if ":" not in line:
                continue
            speaker_path, speaker_id = line.strip().rsplit(":", 1)
            # speaker_path = speaker_path.split('\\')[-1]
            speaker_id = speaker_id.strip()
            mapa_fajlova[speaker_id].append(speaker_path)
            speaker_counts[speaker_id] += 1

    for speaker_id, count in speaker_counts.items():
         if count > 500:
            visak_fajlova = random.sample(mapa_fajlova[speaker_id], count-500)
            for file_str in visak_fajlova:
                file_path = Path(file_str)
            
                if file_path.exists():
                    fi = file_path.name
                    
                    target_path_wav = move_to_path / fi
                    file_path.rename(target_path_wav)
                    json_file = file_path.with_suffix(".json")
                    if json_file.exists():
                        target_path_json = move_to_path / json_file.name
                        json_file.rename(target_path_json)