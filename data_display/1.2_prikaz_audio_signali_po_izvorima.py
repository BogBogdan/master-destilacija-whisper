import matplotlib.pyplot as plt

# Tvoji izvorni podaci
data = {'BOGOLJUB KARIĆ Dosta je rata odbacite političare koji seju mržnju GLOBALNO': 538, 'Dnevnik u 19 Beograd 24.3.2026': 351, 'Najveće Misterije Ledene Pustinje CEO DOKUMENTARAC': 164, 'BAKA PRASE UGOSTIO BIBU I OURMONEYA PRAVE SHOW PRESMEŠNO': 799, 'BEZ CENZURE Puca Srbija Miša Bačulov Aleksandar Jovanović Ćuta Đorđo Đorđić': 971, 'Čujte Srbi Čuvajte se sebe Arčibald Rajs Audio Knjiga': 137, 'MOMCHADIJA IGRA MAFIJU INCOGNITO EDITION': 53, 'Srpska drzava ideja od karadjordja do danas Milo Lompar kod brane': 643, 'Elizabet Lupas Vojvotkinja [Audio_Knjiga] (1.deo) 1/2': 121, 'DA VINČIJEV KOD Den Braun I deo': 96, '24H NA PROTESTU SA STUDENTIMA spavao na ulici': 307, 'Epizoda 2 Četiri decenije Srbije Od otadžbine do privatne države': 302, 'Ako su nove informacije tačne mi srljamo u totalni pakao X33 Nemanja Šarovic Mart 2026': 507, 'DNEVNIK CELA EMISIJA 19.03.2026': 217, 'ČEKAMO 800K SUBA': 515, 'DELIC I MIHAJLO MADIĆ ČITAV RAZGOVOR NARUČENO GREJNO TELO': 819, 'DESNI KLIK Razgovor sa HAKEROM II Hakere hapse zbog mentalnih a ne tehničkih grešaka': 1033, 'NOVO NAJSTRAŠNIJE ČUDOVIŠTE U 99 NOĆI': 561, 'Utisak nedelje Danijela Maletić Milan Ćulibrk i Vladimir Prijović': 412, 'DNEVNIK CELA EMISIJA 25.03.2026': 273, 'POJAVILO SE NEŠTO NOVO U 99 NOĆI': 654, '10 MALIH CRNACA Agata Kristi': 266, 'Dragoslav Mihailović Kad su cvetale tikve Dragoslav Mihailović Audio Knjiga': 820, 'Zapisi iz podzemlja Fjodor Mihailovič Dostojevski Audio Knjiga': 220, 'INTERVJU Vladan Glišić Orešnik bi bio pravi potez Putina kao poklon elitama u Davosu (8.2.2026)': 383, 'Mali Princ Antoan de Sent Egziperi Audio Knjiga': 398, 'Epizoda 1 Četiri decenije Srbije Od otadžbine do privatne države': 287, 'MEŠA SELIMOVIĆ Šuma Audio knjige na srpskom': 152, 'BEZ PARDONA Milan St. Protić SNS je stranka društvenog taloga i bašibozuka': 712, 'Podcast 049 Miloš Milaković': 779, 'PSIHIJATAR MI JE REKAO DA NAÐEM HOBI LJUDI MISLE DA SAM_SELJANKA ali nisam ILDA HUMIĆ HOT DATE': 431, 'Pitanja i odovori monah simeon': 421, 'BAKA PRASE NAJVECA DRAMA NA BALKANU IKADALUX MARKO JACK BRANKO BABIC DEKI BMW JANKO BOX MATCH': 561, 'Od influenserske moći do političke ambicije I Bogdan Ilić Baka Prase I Telcast ep. 65': 454, 'Dan uživo (20.3.2026)': 431, 'Ne jurim da budem najveći samo želim da igram košarku na pravi način I XOs Chat': 564, 'MOMCHADIJA IGRA MAFIJU OG YOUTUBERI EDITION': 54, 'Novak Đoković kod Slavena Bilića Neuspjeh prvaka 7': 393, 'Starac i More Ernest Hemingvej Audio Knjiga': 219, 'Vladalac, politička biografija Aleksandra Vučića, drugi deo': 257, 'Ćao Nevena ZORAN KESIĆ Gde je Kesić': 122, 'UŽIVO Dr Branimir Nestorvić Biću predsednik Srbije': 546, 'N1 Studio Live(25.3.2026)': 401, 'Vučić Rafinerija u režimu tople cirkulacije imamo još četiri dana do potpune obustave rada': 277, 'N1 Direktno(25.3.2026)': 296, 'Veoma sam ponosan na moj period u Crvenoj zvezdi XOs Chat': 367, 'Podcast DLZ i Aleksandar Dikić 29.mart put u slobodu': 375, 'INTERVJU Jasmin Topalović Dolazimo do vrha ciklusa bliži se sukob civilizacija (26.2.2026)': 372, 'INTERVJU Bogoljub Karić Mnogi se plaše mog povratka jer još uvek pamte salatu (24.2.2026)': 318, 'INTERVJU Branimir Nestorović Tramp je upao u zamku Rusija i Kina pomažu otpor Irana (21.3.2026)': 309, 'INTERVJU Aleksandar Pavić Knjiga otkrovenja objašnjava današnji rat na Bliskom istoku (5.3.2026)': 367, 'INTERVJU Danijel Simić Tramp pokušava da slomi Iran ali stvari ne idu po planu (27.3.2026)': 476, 'Epizoda 5 Četiri decenije Srbije Od otadžbine do privatne države': 309, 'INTERVJU Velibor Vukašinović Vekovima skrivani planovi elita sada izlaze na površinu (13.3.2026)': 342, 'Mudja PODCAST 004 SerbianGamesBL': 765, 'Stranac Alber Kami Audio Knjiga': 281, 'Jevrejsko Pitanje F.M. Dostojevski Audio Knjiga': 56, 'ŠPIJUNKA Paulo Koeljo': 139}

# Paterni za prepoznavanje klasa
audio_knjige_paterni = ["audio knjiga", "audio_knjiga", "audio knjige", "agata kristi", "dostojevski", "koeljo", "den braun", "hemingvej", "kami", "mihailović", "sent egziperi", "selimović"]
intervjui_paterni = ["intervju", "podcast", "podkast", "utisak nedelje", "bez cenzure", "bez pardona", "telcast", "desni klik", "razgovor"]

# Sortiranje
sorted_data = dict(sorted(data.items(), key=lambda item: item[1]))
values = list(sorted_data.values())
boje = []

# Brojači za kumulativnu statistiku
ukupno_audio_knjige = 0
ukupno_intervjui = 0
ukupno_ostalo = 0

# Liste za ispis u konzoli
lista_audio_knjiga = []
lista_intervjua = []
lista_ostalog = []

for naslov, broj in sorted_data.items():
    naslov_lower = naslov.lower()
    
    # Redosled provere: prvo audio knjige, pa intervjui/podcasti, pa sve ostalo
    if any(patern in naslov_lower for patern in audio_knjige_paterni):
        boje.append('#1e3a8a')  # Tamnoplava
        ukupno_audio_knjige += broj
        lista_audio_knjiga.append((naslov, broj))
    elif any(patern in naslov_lower for patern in intervjui_paterni):
        boje.append('#ea580c')  # Narandžasta za Intervjue
        ukupno_intervjui += broj
        lista_intervjua.append((naslov, broj))
    else:
        boje.append('#93c5fd')  # Svetloplava za Ostalo (Vesti, zabava, YT klipovi)
        ukupno_ostalo += broj
        lista_ostalog.append((naslov, broj))

# Ispis listi u konzolu
print("\n" + "="*20 + " LISTA AUDIO KNJIGA " + "="*20)
for naslov, broj in lista_audio_knjiga:
    print(f"  - [{broj}] {naslov}")

print("\n" + "="*20 + " LISTA INTERVJUA / PODCASTA " + "="*20)
for naslov, broj in lista_intervjua:
    print(f"  - [{broj}] {naslov}")

print("\n" + "="*20 + " LISTA OSTALOG MATERIJALA (ZABAVA / VESTI) " + "="*20)
for naslov, broj in lista_ostalog:
    print(f"  - [{broj}] {naslov}")

# Kumulativna statistika na dnu konzole
print("\n" + "=" * 50)
print("STATISTIKA PO KATEGORIJAMA (UKUPAN BROJ UZORAKA):")
print(f"  Audio knjige:               {ukupno_audio_knjige:,} uzoraka")
print(f"  Intervjui i Podcasti:       {ukupno_intervjui:,} uzoraka")
print(f"  Ostali zabavni/info mediji:  {ukupno_ostalo:,} uzoraka")
print(f"  Ukupno u datasetu:          {ukupno_audio_knjige + ukupno_intervjui + ukupno_ostalo:,} uzoraka")
print("=" * 50)

# Kreiranje i prikaz grafika
plt.figure(figsize=(4, 3), dpi=300) 
plt.barh(range(len(values)), values, color=boje)
plt.xlabel('Broj pojavljivanja')
plt.title(f'Dijagnostika: Distribucija uzoraka po tri kategorije izvora', fontsize=7, fontweight='bold')
plt.yticks([]) 

# Definisanje elemenata legende za sve tri boje
plt.plot([], [], color='#1e3a8a', label='Audio knjige', linewidth=10)
plt.plot([], [], color='#ea580c', label='Intervjui / Podcasti', linewidth=10)
plt.plot([], [], color='#93c5fd', label='Ostali zavano/inforamtivni materijal', linewidth=10)
plt.legend(loc='lower right')

plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()