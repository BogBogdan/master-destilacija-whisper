import sys
import pickle

# Podešavanje UTF-8 ispisa za Windows konzolu
sys.stdout.reconfigure(encoding='utf-8')

PICKLE_FILE = "./../results/splitovani_podaci_3.1_stratifikacija.pkl"  # Ovde unesi putanju do tvog fajla

def main():
    try:
        print(f"Učitavam pickle fajl: {PICKLE_FILE}...")
        with open(PICKLE_FILE, "rb") as f:
            podaci = pickle.load(f)
        
        # Provera da li je učitani objekat rečnik
        if not isinstance(podaci, dict):
            print("Greška: Glavni objekat u pickle fajlu nije rečnik (dict), pa mu ne mogu pristupiti preko ključa.")
            sys.exit(1)
            
        # Provera da li ključ X_train uopšte postoji
        if "X_train" not in podaci:
            print(f"Greška: Ključ 'X_train' ne postoji u ovom fajlu. Dostupni ključevi su: {list(podaci.keys())}")
            sys.exit(1)
            
        x_train = podaci["X_train"]
        print("\n" + "="*60)
        print(f"PRIKAZ PRVIH 5 ELEMENATA IZ 'X_train' (Tip: {type(x_train).__name__})")
        print("="*60)
        
        # Ispis u zavisnosti od tipa strukture (podržava liste, numpy nizove i torch tensore)
        if hasattr(x_train, "shape") or isinstance(x_train, list):
            # Uzimamo prvih 5 elemenata kroz slicing
            prvih_pet = x_train[:5]
            
            for i, element in enumerate(prvih_pet, 1):
                print(f"\n🔹 Element {i}:")
                # Ako element ima dimenzije (npr. matrica/spektrogram), ispiši i oblik
                if hasattr(element, "shape"):
                    print(f"  [Shape: {list(element.shape)}]")
                print(element)
        else:
            print(f"Struktura ne podržava indeksiranje (slicing). Cela vrednost ključa je:\n{x_train}")
            
        print("\n" + "="*60)
        
    except FileNotFoundError:
        print(f"Greška: Fajl '{PICKLE_FILE}' nije pronađen. Proveri putanju.")
    except Exception as e:
        print(f"Greška: {e}")

if __name__ == "__main__":
    main()