
import os
import json
from collections import Counter
from sklearn.model_selection import train_test_split
import pickle

niz_stratifikacija = list()
ulazni_p = list()
izlazni_p = list() 

for file in os.listdir("./../datasets/dataset_final"):

    if file.endswith(".json"):

        file_path = os.path.join("./../datasets/dataset_final", file)
        try:
            with open(file_path,"r", encoding="utf-8") as f:

              
                data = json.load(f)
                

                if data["shorter_than_30_seconds"] == True:

                    wav_file = file_path.replace(".json",".wav")

                    if os.path.exists(wav_file) and "text_ground" in data:
                        niz_stratifikacija.append(data["audio_path"])
                        ulazni_p.append(wav_file) #Sve putanje
                        izlazni_p.append(data["text_ground"])
                        

        except Exception as e:
            print(f"Greska pri obradi fajla {file_path}: {e}")

#Grupisanje za mene
brza_mapa = Counter(niz_stratifikacija)
print(brza_mapa)

# Podela

X_train_n_val, X_test, y_train_n_val, y_test, stratify_temp, stratify_test = train_test_split(
    ulazni_p, 
    izlazni_p,
    niz_stratifikacija, 
    test_size= 0.1, 
    random_state= 42, 
    stratify= niz_stratifikacija)

X_train, X_val, y_train, y_val, stratify_train, stratify_val = train_test_split(
    X_train_n_val, 
    y_train_n_val,
    stratify_temp,
    test_size=0.1111,
    random_state= 42,
    stratify= stratify_temp)

#logs

print("\n" + "="*40)
print(" STATISTIKA PO SKUPOVIMA")
print("="*40)
print(f"Ukupno validnih uzoraka u datasetu: {len(ulazni_p)}\n")

print(f"TRENING SET:    {len(X_train)} uzoraka")
print(f"VALIDACIONI SET: {len(X_val)} uzoraka")
print(f"TEST SET:       {len(X_test)} uzoraka")
print("-"*40)

print("RASPODELA VRSTA (KATEGORIJA) PO SKUPOVIMA:\n")

print("Trening:", dict(Counter(stratify_train)))
print("Validacija:", dict(Counter(stratify_val)))
print("Test:", dict(Counter(stratify_test)))
print("="*40)

#Upisi u folder

with open("./../results/splitovani_podaci_3.1_stratifikacija.pkl", "wb") as f:
    pickle.dump({
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test
    }, f)