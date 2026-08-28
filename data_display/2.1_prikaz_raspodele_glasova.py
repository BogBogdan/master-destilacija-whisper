import sys
from collections import Counter
import matplotlib.pyplot as plt

MAPPING_FILE = "./../results/speaker_mapping_2.2_grupisanje_uzoraka_po_glasu.txt"

def analyze_and_plot():
  
    speaker_counts = Counter()
    
    try:
        with open(MAPPING_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                _, speaker_id = line.strip().rsplit(":", 1)
                speaker_id = speaker_id.strip()
                speaker_counts[speaker_id] += 1
    except FileNotFoundError:
        print(f"GREŠKA: Ne mogu da pronađem fajl {MAPPING_FILE}")
        sys.exit(1)

    if not speaker_counts:
        print("GREŠKA: Fajl je prazan ili pogrešno parsiran.")
        sys.exit(1)

    # Sortiranje govornika po broju snimaka (opadajući redosled)
    sorted_speakers = speaker_counts.most_common()
    
    total_speakers = len(speaker_counts)
    counts = [item[1] for item in sorted_speakers]
    total_files = sum(counts)
    
    # 2. Ispis detaljne tekstualne tabele u terminalu
    print("\n" + "="*50)
    print(f" DETALJNA STATISTIKA PO GOVORNIKU (Ukupno: {total_speakers})")
    print("="*50)
    print(f"{'ID Govornika':<15} | {'Broj audio snimaka (replika)':<10}")
    print("-"*50)
    for spk_id, count in sorted_speakers:
        print(f"Govornik {spk_id:<6} | {count:<10} fajlova")
    print("="*50)
    
    print(f"Ukupno audio fajlova: {total_files}")
    print(f"Prosečan broj snimaka po govorniku: {total_files / total_speakers:.2f}")
    print(f"Najmanje snimaka: {min(counts)} | Najviše snimaka: {max(counts)}")
    print("="*50 + "\n")

    # 3. Kreiranje jasnog Bar Plota (Stubičnog dijagrama) bez labela
    plt.figure(figsize=(10, 6))
    
    # Izvlačimo vrednosti
    speaker_labels = [f"G_{item[0]}" for item in sorted_speakers]
    
    
    plt.bar(speaker_labels, counts, color='royalblue', edgecolor='black', alpha=0.8)
    
    # KLJUČNA LINIJA: Logaritamska skala rešava problem sabijenog repa
    plt.yscale('log')
    
    plt.title("Raspodela audio snimaka po govorniku (Logaritamska skala)", fontsize=14, fontweight='bold')
    plt.xlabel("ID Govornika (Sortirano opadajuće)", fontsize=12)
    plt.ylabel("Broj audio snimaka - Log skala", fontsize=12)
    
    plt.xticks([]) 
    plt.grid(axis='y', linestyle='--', alpha=0.5, which="both") # 'both' uključuje i pomoćne linije mreže
    
    plt.tight_layout()
    plt.savefig("raspodela_govornika_log.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    analyze_and_plot()