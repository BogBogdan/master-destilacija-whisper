import os
import sys
import json
from pathlib import Path
from difflib import SequenceMatcher

# Podešavanje UTF-8 kodiranja da ne puca ispis na Windows-u
sys.stdout.reconfigure(encoding='utf-8')

# Pragovi za analizu i filtriranje
THRESHOLD = 0.40
CRITICAL_THRESHOLD = 0.40

# Direktorijumi koje pretražujemo
DATASETS_DIRS = [
    "./../datasets/dataset_final",
    "./../datasets/dataset_unikatni",
    "./../datasets/dataset_visak_uzorci"
]

OUTPUT_FILE = "./../results/provera_slicnosti_3.3_string_comparation.txt"
OUTPUT_BAD_FILE = "./../results/kriticno_losi_3.3_ispod_0.7.txt"

# Rečnik za preslikavanje srpske ćirilice u latinicu
CIRILICA_U_LATINICU = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'ђ': 'đ', 'е': 'e', 'ж': 'ž',
    'з': 'z', 'и': 'i', 'ј': 'j', 'к': 'k', 'л': 'l', 'љ': 'lj', 'м': 'm', 'н': 'n',
    'њ': 'nj', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'ћ': 'ć', 'у': 'u',
    'ф': 'f', 'х': 'h', 'ц': 'c', 'ч': 'č', 'џ': 'dž', 'ш': 'š'
}

def konvertuj_u_latinicu(tekst):
    if not tekst:
        return ""
    # Sve prebacujemo u mala slova radi konzistentnosti poređenja
    tekst = tekst.lower()
    
    # Zamena digrafa sa dva karaktera
    tekst = tekst.replace('љ', 'lj').replace('њ', 'nj').replace('џ', 'dž')
    
    # Zamena pojedinačnih ćiriličnih karaktera
    transkribovan_tekst = "".join(CIRILICA_U_LATINICU.get(char, char) for char in tekst)
    return transkribovan_tekst.strip()

def izracunaj_slicnost(a, b):
    a_lat = konvertuj_u_latinicu(a)
    b_lat = konvertuj_u_latinicu(b)
    return SequenceMatcher(None, a_lat, b_lat).ratio()

def main():
    json_files = []
    for d in DATASETS_DIRS:
        dir_path = Path(d)
        if dir_path.is_dir():
            found = list(dir_path.rglob("*.json"))
            json_files.extend(found)
            print(f"Pronađeno {len(found)} JSON fajlova u: {dir_path.resolve()}")
        else:
            print(f"Upozorenje: Direktorijum '{d}' ne postoji ili nije validan.")

    total_files = len(json_files)
    if total_files == 0:
        print("Greška: Nije pronađen nijedan JSON fajl.")
        sys.exit(1)

    print(f"\nUkupno pronađeno JSON fajlova za analizu: {total_files}")
    print(f"Glavni prag sličnosti: {THRESHOLD}")
    print(f"Kritični prag za izdvajanje: < {CRITICAL_THRESHOLD}\n")

    bad_score_count = 0
    critical_score_count = 0
    
    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    bad_output_path = Path(OUTPUT_BAD_FILE)
    
    # Otvaramo oba fajla istovremeno
    with open(output_path, "w", encoding="utf-8") as fw, open(bad_output_path, "w", encoding="utf-8") as f_bad:
        
        # Zaglavlje za glavni izveštaj
        fw.write("="*70 + "\n")
        fw.write(f"IZVEŠTAJ O PROVERI SLIČNOSTI IZMEĐU TEXT_W I TEXT_GROUND (UVEK LATINICA)\n")
        fw.write(f"Ukupno analizirano fajlova: {total_files}\n")
        fw.write(f"Prag za loš skor: < {THRESHOLD}\n")
        fw.write("="*70 + "\n\n")

        # Zaglavlje za kritične fajlove (< 0.7)
        f_bad.write("="*70 + "\n")
        f_bad.write(f"FAJLOVI SA KRITIČNIM SKOROM SLIČNOSTI (MANJIM OD {CRITICAL_THRESHOLD})\n")
        f_bad.write(f"Ovi uzorci su kandidati za trajno izbacivanje iz dataseta\n")
        f_bad.write("="*70 + "\n\n")

        for idx, filepath in enumerate(json_files, 1):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"Greška pri čitanju fajla {filepath}: {e}")
                continue

            text_w = data.get("text_w", data.get("tekst", ""))
            text_ground = data.get("text_ground", data.get("tekst_obradjen", ""))

            if not text_w and not text_ground:
                continue

            skor = izracunaj_slicnost(text_w, text_ground)

            # 1. Provera za opšti loš skor (< 0.85) -> ide u glavni izveštaj
            if skor < THRESHOLD:
                bad_score_count += 1
                
                izvestaj_str = (
                    f"Fajl: {filepath.relative_to(filepath.parents[2])}\n"
                    f"Skor sličnosti: {skor:.4f}\n"
                    f"text_w (Original):      {text_w}\n"
                    f"text_ground (Obradjen): {text_ground}\n"
                    f"{"-" * 50}\n\n"
                )
                fw.write(izvestaj_str)
                
                # 2. Provera za kritičan skor (< 0.70) -> ide i u poseban fajl
                if skor < CRITICAL_THRESHOLD:
                    critical_score_count += 1
                    f_bad.write(izvestaj_str)

            # Ispis napretka u konzoli
            if idx % 1000 == 0 or idx == total_files:
                print(f"Obrađeno: {idx}/{total_files} ({idx*100//total_files}%) | Loši (<0.85): {bad_score_count} | Kritični (<0.7): {critical_score_count}")

        # Upis rezimea na kraj glavnog fajla
        fw.write("\n" + "="*70 + "\n")
        fw.write(f"REZIME ANALIZE:\n")
        fw.write(f"Ukupno obrađeno fajlova: {total_files}\n")
        fw.write(f"Broj fajlova sa lošim skorom (< {THRESHOLD}): {bad_score_count} ({bad_score_count*100/total_files:.2f}%)\n")
        fw.write(f"Broj fajlova sa kritičnim skorom (< {CRITICAL_THRESHOLD}): {critical_score_count} ({critical_score_count*100/total_files:.2f}%)\n")
        fw.write("="*70 + "\n")

        # Upis rezimea na kraj fajla sa škartom
        f_bad.write("\n" + "="*70 + "\n")
        f_bad.write(f"UKUPNO PRONAĐENO KRITIČNIH FAJLOVA (< {CRITICAL_THRESHOLD}): {critical_score_count}\n")
        f_bad.write("="*70 + "\n")

    print("\n" + "="*50)
    print("ANALIZA ZAVRŠENA!")
    print(f"Ukupno obrađeno: {total_files}")
    print(f"Broj uzoraka sa skorom < 0.85: {bad_score_count}")
    print(f"Broj uzoraka sa skorom < 0.70: {critical_score_count} (Sačuvani u posebnom fajlu)")
    print(f"Glavni izveštaj: {output_path.resolve()}")
    print(f"Kritični fajlovi: {bad_output_path.resolve()}")
    print("="*50)

if __name__ == "__main__":
    main()