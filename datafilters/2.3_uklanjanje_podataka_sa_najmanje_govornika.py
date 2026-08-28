from pathlib import Path
from collections import Counter

folder_path = Path("./../datasets/dataset_final")

path_govornici = "./../results/speaker_mapping_2.2_grupisanje_uzoraka_po_glasu.txt"
move_to_path = Path("./../datasets/dataset_unikatni")
mapa_g = {}
speaker_counts = Counter()

with open(path_govornici, "r", encoding="UTF-8") as mapa:
    for line in mapa:
            if ":" not in line:
                continue
            speaker_path, speaker_id = line.strip().rsplit(":", 1)
            # speaker_path = speaker_path.split('\\')[-1]
            speaker_id = speaker_id.strip()
            mapa_g[speaker_path] = speaker_id
            speaker_counts[speaker_id] += 1
    for file in folder_path.iterdir():
        
        if file.suffix == ".wav":
            if speaker_counts[mapa_g[str(file)]] < 10:
                fi = str(file).split('\\')[-1]
                target_path = move_to_path / fi.split('\\')[-1]
                file.rename(target_path)

                json_file = file.with_suffix(".json")
                if json_file.exists():
                    json_file.rename(move_to_path / fi.replace(".wav", ".json"))