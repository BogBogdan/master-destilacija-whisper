"""
Skripta za kopiranje dataseta i preimenovanje JSON polja.

Kopira ceo folder i u kopiji menja JSON polja iz srpskih naziva
u engleske nazive prema sledećem mapiranju:

    tekst           -> text_w
    procenat_sigurnosti -> confidance_score
    kraci_od_30_sekundi -> shorter_than_30_seconds
    tekst_obradjen  -> text_ground
    metadata        -> metadata  (ostaje isto)
    id              -> id        (ostaje isto)
    audio_path      -> audio_path (ostaje isto)
    src             -> src       (ostaje isto)

Korišćenje:
    python rename_json_fields.py <putanja_do_izvornog_foldera> [<putanja_do_odredišnog_foldera>]

Ako se ne navede odredišni folder, kreira se sa sufiksom '_renamed'.
"""

import json
import os
import shutil
import sys
from pathlib import Path


# Mapiranje starih naziva polja -> novi nazivi polja
FIELD_MAPPING = {
    "tekst": "text_w",
    "procenat_sigurnosti": "confidance_score",
    "kraci_od_30_sekundi": "shorter_than_30_seconds",
    "tekst_obradjen": "text_ground",
    # Polja koja ostaju ista (navedena radi kompletnosti)
    "metadata": "metadata",
    "id": "id",
    "audio_path": "audio_path",
    "src": "src",
}

# Željeni redosled polja u izlaznom JSON-u
FIELD_ORDER = [
    "text_w",
    "confidance_score",
    "shorter_than_30_seconds",
    "text_ground",
    "metadata",
    "id",
    "audio_path",
    "src",
]


def rename_fields(data: dict) -> dict:
    """Preimenuj polja u JSON objektu prema mapiranju."""
    new_data = {}
    for old_key, value in data.items():
        new_key = FIELD_MAPPING.get(old_key, old_key)
        new_data[new_key] = value
    return new_data


def reorder_fields(data: dict) -> dict:
    """Poređaj polja prema željenom redosledu."""
    ordered = {}
    for key in FIELD_ORDER:
        if key in data:
            ordered[key] = data[key]
    # Dodaj eventualna preostala polja koja nisu u FIELD_ORDER
    for key in data:
        if key not in ordered:
            ordered[key] = data[key]
    return ordered


def process_json_file(filepath: Path) -> tuple[bool, str]:
    """
    Obradi jedan JSON fajl: preimenuj polja i sačuvaj.
    Vraća (uspeh, poruka).
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return False, f"Greška pri čitanju {filepath}: {e}"

    # Preimenuj i poređaj polja
    renamed = rename_fields(data)
    ordered = reorder_fields(renamed)

    # Zapiši nazad
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=4)

    return True, f"OK: {filepath.name}"


def main():
    if len(sys.argv) < 2:
        print("Korišćenje: python rename_json_fields.py <izvorni_folder> [<odredišni_folder>]")
        print()
        print("Primer:")
        print("  python rename_json_fields.py ./datasets/dataset")
        print("  python rename_json_fields.py ./datasets/dataset ./datasets/dataset_renamed")
        sys.exit(1)

    source_dir = Path(sys.argv[1]).resolve()
    if not source_dir.is_dir():
        print(f"Greška: '{source_dir}' nije validan folder.")
        sys.exit(1)

    # Odredišni folder
    if len(sys.argv) >= 3:
        dest_dir = Path(sys.argv[2]).resolve()
    else:
        dest_dir = source_dir.parent / (source_dir.name + "_renamed")

    if dest_dir.exists():
        print(f"Greška: Odredišni folder '{dest_dir}' već postoji.")
        print("Obrišite ga ili navedite drugi naziv.")
        sys.exit(1)

    # Kopiraj ceo folder
    print(f"Kopiram folder:")
    print(f"  Izvor:    {source_dir}")
    print(f"  Odredište: {dest_dir}")
    print()

    shutil.copytree(source_dir, dest_dir)
    print("Kopiranje završeno.")
    print()

    # Pronađi sve JSON fajlove u kopiji
    json_files = sorted(dest_dir.rglob("*.json"))
    total = len(json_files)
    success = 0
    errors = 0

    print(f"Pronađeno {total} JSON fajlova. Obrađujem...")
    print()

    for i, json_file in enumerate(json_files, 1):
        ok, msg = process_json_file(json_file)
        if ok:
            success += 1
        else:
            errors += 1
            print(f"  [GREŠKA] {msg}")

        # Prikaži napredak svakih 100 fajlova
        if i % 100 == 0 or i == total:
            print(f"  Napredak: {i}/{total} ({i*100//total}%)")

    print()
    print("=" * 50)
    print(f"Završeno!")
    print(f"  Ukupno fajlova:  {total}")
    print(f"  Uspešno:         {success}")
    print(f"  Grešaka:         {errors}")
    print(f"  Izlazni folder:  {dest_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
