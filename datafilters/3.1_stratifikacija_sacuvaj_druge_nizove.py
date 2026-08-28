import os
import json
import pickle
import sys

def procesiraj_folder(folder_path, error_file_path):
    """
    Prolazi kroz zadati folder, cita JSON fajlove, filtrira audio snimke kraće od 30s,
    strogo proverava uparenost fajlova i vraca listu ulaza (wav) i izlaza (tekst).
    Sve fajlove koji se preskoče ili bace grešku zapisuje u error_file.
    """
    ulazni_p = []
    izlazni_p = []
    
    if not os.path.exists(folder_path):
        print(f"UPOZORENJE: Folder {folder_path} ne postoji!")
        return ulazni_p, izlazni_p

    with open(error_file_path, "a", encoding="utf-8") as ef:
        for file in os.listdir(folder_path):
            if file.endswith(".json"):
                file_path = os.path.join(folder_path, file)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        
                    # 1. Provera uslova za dužinu
                    if data.get("shorter_than_30_seconds") != True:
                        ef.write(f"[PRESKOČENO - DUŽINA] Fajl: {file_path} | Razlog: Audio je duži od 30 sekundi.\n")
                        continue
                        
                    # 2. Provera da li postoji text_ground ključ
                    if "text_ground" not in data:
                        ef.write(f"[PRESKOČENO - TEKST] Fajl: {file_path} | Razlog: Nedostaje 'text_ground' ključ u JSON-u.\n")
                        continue
                        
                    wav_file = file_path.replace(".json", ".wav")
                    
                    # 3. Stroga provera postojanja .wav fajla na disku
                    if os.path.exists(wav_file):
                        ulazni_p.append(wav_file)
                        izlazni_p.append(data["text_ground"])
                    else:
                        ef.write(f"[GREŠKA - NEDOSTAJE WAV] Fajl: {file_path} | Razlog: JSON postoji, ali .wav fajl ne postoji na putanji {wav_file}.\n")
                                
                except json.JSONDecodeError:
                    ef.write(f"[KRITIČNA GREŠKA - KORUPCIJA] Fajl: {file_path} | Razlog: JSON fajl je oštećen i ne može se parsirati.\n")
                except Exception as e:
                    ef.write(f"[NEPOZNATA GREŠKA] Fajl: {file_path} | Opis greške: {str(e)}\n")
                
    # Interna kontrola strukture
    if len(ulazni_p) != len(izlazni_p):
        print(f"KRITIČNA GREŠKA: Interni nizovi za {folder_path} nisu iste dužine!")
        sys.exit(1)
        
    return ulazni_p, izlazni_p

if __name__ == '__main__':
    putanja_unikatni = "./../datasets/dataset_unikatni"
    putanja_visak = "./../datasets/dataset_visak_uzorci"
    
    izlazni_pkl = "./../results/data_unseen_and_extra_3.1_stratifikacija_sacuvaj_druge_nizove.pkl"
    putanja_za_greske = "./../results/errors/greske_pri_procesiranju.txt"
    
    # Osiguraj da svi potrebni folderi za rezultate i greške postoje
    os.makedirs(os.path.dirname(izlazni_pkl), exist_ok=True)
    os.makedirs(os.path.dirname(putanja_za_greske), exist_ok=True)
    
    # Inicijalizacija/Resetovanje error fajla za pokretanje
    with open(putanja_za_greske, "w", encoding="utf-8") as ef:
        ef.write("=== LOG GREŠAKA I PRESKOČENIH FAJLOVA INICIJALIZOVAN ===\n\n")

    print("Započeto procesiranje foldera...")
    
    # 1. Obrada dataset_unikatni -> test_unseen
    X_test_unseen, y_test_unseen = procesiraj_folder(putanja_unikatni, putanja_za_greske)
    
    # 2. Obrada dataset_visak_uzorci -> train_extra
    X_train_extra, y_train_extra = procesiraj_folder(putanja_visak, putanja_za_greske)
    
    # Verifikacija dužina pre finalnog čuvanja
    if len(X_test_unseen) != len(y_test_unseen) or len(X_train_extra) != len(y_train_extra):
        print("GRESKA: Detektovano neslaganje u dužinama nizova nakon obrade!")
        sys.exit(1)

    print("\n" + "="*40)
    print(" STATISTIKA KREIRANIH PODATAKA")
    print("="*40)
    print(f"TEST UNSEEN SKUP:  {len(X_test_unseen)} uzoraka")
    print(f"TRAIN EXTRA SKUP:  {len(X_train_extra)} uzoraka")
    print("="*40)
    print(f"Sve eventualne greške i razlozi preskakanja su upisani u:\n-> {putanja_za_greske}")
    print("="*40)
    
    # 3. Upisivanje ispravnih podataka u .pkl
    with open(izlazni_pkl, "wb") as f:
        pickle.dump({
            "X_test_unseen": X_test_unseen,
            "y_test_unseen": y_test_unseen,
            "X_train_extra": X_train_extra,
            "y_train_extra": y_train_extra
        }, f)
        
    print(f"\nUspešno završeno i sačuvano u: {izlazni_pkl}")