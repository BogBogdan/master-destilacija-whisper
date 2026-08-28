import pickle

with open('./../serbian_multi_dataset/pickle/finalna_data_split.pkl', 'rb') as f:
    data = pickle.load(f)

# Da vidiš prva 3 uzorka iz X_train i njihove labele iz y_train
print("--- PRIMERI IZ TRENING SETA ---")
for i in range(3):
    print(f"\nUzorak {i+1}:")
    print("X (Podatak):", data['X_train'][i])
    print("y (Labela):", data['y_train'][i])

# Da vidiš dimenzije (dužine) svih setova pregledno
print("\n--- PREGLED SVIH SETOVA ---")
for key in data.keys():
    print(f"{key}: {len(data[key])} elemenata")