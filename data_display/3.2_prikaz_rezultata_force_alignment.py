import os
import sys
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Podešavanje UTF-8 kodiranja da ne puca ispis na Windows-u
sys.stdout.reconfigure(encoding='utf-8')

RESULTS_FILE = "./../results/all_results_3.2_force_alignment_dataset_final.txt"
OUTPUT_IMAGE_DISTRIBUTION = "3.2_analiza_distribucija_skorova.png"
OUTPUT_IMAGE_CATEGORIES = "3.2_analiza_kategorije_kvaliteta.png"

def analyze_and_plot():
    # Provera da li fajl postoji
    if not os.path.exists(RESULTS_FILE):
        print(f"GREŠKA: Ne mogu da pronađem fajl sa rezultatima na putanji: {os.path.abspath(RESULTS_FILE)}")
        sys.exit(1)

    print("Učitavam i analiziram rezultate poravnanja...")

    scores = []
    categories = []
    
    score_pattern = re.compile(r"Sirovi prosečni alignment skor:\s*([\d\.-]+)\s*za")

    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        content = f.read()

    # Razbijanje na blokove po separatoru
    blocks = content.split("--- REZULTAT FORCED ALIGNMENT-A ---")
    
    for block in blocks[1:]:
        score_match = score_pattern.search(block)
        if score_match:
            score = float(score_match.group(1))
            scores.append(score)
            
            # Kategorizacija na osnovu sadržaja bloka
            if "ODLIČAN ALIGNMENT" in block:
                categories.append("ODLIČAN")
            elif "PRIHVATLJIV ALIGNMENT" in block:
                categories.append("PRIHVATLJIV")
            elif "LOŠ ALIGNMENT" in block:
                categories.append("LOŠ")
            else:
                # Fallback u slučaju da nema teksta kategorije
                if score > 10.0:
                    categories.append("ODLIČAN")
                elif score > 5.0:
                    categories.append("PRIHVATLJIV")
                else:
                    categories.append("LOŠ")

    total_samples = len(scores)
    if total_samples == 0:
        print("GREŠKA: Nisu pronađeni validni podaci u fajlu.")
        sys.exit(1)

    # Računanje statistike
    min_score = np.min(scores)
    max_score = np.max(scores)
    mean_score = np.mean(scores)
    std_score = np.std(scores)

    # Brojanje kategorija
    cat_counts = {
        "ODLIČAN": categories.count("ODLIČAN"),
        "PRIHVATLJIV": categories.count("PRIHVATLJIV"),
        "LOŠ": categories.count("LOŠ")
    }

    # Ispis u konzoli
    print("\n" + "="*50)
    print(" STATISTIKA FORCE ALIGNMENT REZULTATA")
    print("="*50)
    print(f"Ukupan broj uzoraka: {total_samples:,}")
    print(f"Minimalni skor:      {min_score:.4f}")
    print(f"Maksimalni skor:     {max_score:.4f}")
    print(f"Prosečni skor:       {mean_score:.4f}")
    print(f"Standardna devijacija:{std_score:.4f}")
    print("-"*50)
    print("KATEGORIJE KVALITETA:")
    for cat, count in cat_counts.items():
        percentage = (count / total_samples) * 100
        print(f"  - {cat:<12}: {count:<6} ({percentage:.2f}%)")
    print("="*50 + "\n")

    # 1. Grafikon distribucije skorova (histogram i KDE)
    plt.figure(figsize=(8, 6), dpi=300)
    # Histogram
    plt.hist(scores, bins=50, density=True, color='royalblue', edgecolor='black', alpha=0.7, label='Histogram')
    
    # KDE (Kernel Density Estimate) aproksimacija
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(scores)
    x_range = np.linspace(min_score - 1, max_score + 1, 300)
    plt.plot(x_range, kde(x_range), color='darkblue', linewidth=2.5, label='Gustina raspodele (KDE)')
    
    plt.axvline(mean_score, color='red', linestyle='--', linewidth=1.5, label=f'Prosek ({mean_score:.2f})')
    
    plt.title("Distribucija skorova poravnanja (Alignment Scores)", fontsize=14, fontweight='bold')
    plt.xlabel("Sirovi prosečni alignment skor", fontsize=12)
    plt.ylabel("Gustina", fontsize=12)
    plt.grid(axis='both', linestyle='--', alpha=0.5)
    plt.legend(loc='upper left', fontsize=10)
    
    # Dodavanje info box-a sa statistikom u sam grafikon
    stats_text = (
        f"Ukupno uzoraka: {total_samples:,}\n"
        f"Prosečni skor: {mean_score:.2f}\n"
        f"Min skor: {min_score:.2f} | Max skor: {max_score:.2f}\n"
        f"Std dev: {std_score:.2f}"
    )
    plt.gca().text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.8),
                   fontsize=10)
                   
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE_DISTRIBUTION, dpi=300)
    print(f"Grafikon distribucije skorova je sačuvan kao: {os.path.abspath(OUTPUT_IMAGE_DISTRIBUTION)}")
    plt.show()
    plt.close()

    # 2. Grafikon kategorija kvaliteta
    plt.figure(figsize=(8, 6), dpi=300)
    labels = list(cat_counts.keys())
    counts = list(cat_counts.values())
    colors = ['#22c55e', '#f59e0b', '#ef4444'] # Zelena (Odličan), Narandžasta (Prihvatljiv), Crvena (Loš)
    
    bars = plt.bar(labels, counts, color=colors, edgecolor='black', alpha=0.8)
    plt.title("Podela uzoraka po kvalitetu poravnanja", fontsize=14, fontweight='bold')
    plt.ylabel("Broj uzoraka", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Dodavanje vrednosti i procenata iznad stubića
    for bar in bars:
        height = bar.get_height()
        percentage = (height / total_samples) * 100
        plt.gca().annotate(f'{int(height):,}\n({percentage:.1f}%)',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),  # 5 bodova pomeraj vertikalno
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
                    
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE_CATEGORIES, dpi=300)
    print(f"Grafikon kategorija kvaliteta je sačuvan kao: {os.path.abspath(OUTPUT_IMAGE_CATEGORIES)}")
    plt.show()
    plt.close()

if __name__ == "__main__":
    analyze_and_plot()
