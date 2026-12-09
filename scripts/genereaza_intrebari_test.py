"""Ciorna setului de întrebări de test (evaluarea căutării și a refuzului), din tabelele fișelor tehnice.

Setul final e data/evaluare/intrebari_test.csv, REVIZUIT DE OM: scriptul doar propune o ciornă și
nu suprascrie fișierul existent (decât cu --force). Fișele și rândurile se aleg aleator, cu sămânță
fixă, ca alegerea să nu fie făcută „pe gustul” căutării; formularea în română vine din șabloane.

Tipuri de întrebări:
  rand        un rând din tabel ("Cât consumă NVR-ul NVR4208-EI?"); răspunsul = valoarea din tabel
  grupa       o grupă întreagă ("Ce porturi are NVR-ul X?"); răspunsul = valorile a 2 rânduri-cheie
  tehnologie  o funcție descrisă pe pagina 1 ("Ce este Smart Dual Light?"); orice fișă care o descrie
  procedura   „cum fac...” cu o parte din răspuns în fișă ("Cum resetez camera X?" -> are buton de reset)
  fara_raspuns  model absent, informație care nu e în fișe (preț, garanție), alt producător, alt domeniu,
              procedură (pași de configurare sau depanare: "Am uitat parola la NVR. Ce pot face?")

Coloanele CSV-ului (separator ;, se deschide direct în Excel):
  id, tip, categorie, intrebare,
  fise              fișele acceptate, separate cu " || "  ("*" = orice fișă; gol la fara_raspuns)
  raspuns           fragmentele care dovedesc răspunsul, separate cu " || ": un chunk e relevant dacă e
                    dintr-o fișă acceptată și conține cel puțin un fragment (comparat fără diferențe
                    de spații și de litere mari/mici). La rand și grupa, fragmentul e rândul întreg
                    din tabel ("|Wi-Fi|Yes|"): o valoare scurtă ca "Yes" s-ar potrivi și cu alte rânduri.
                    "<fișă> :: <fragment>" = sursă în plus, acceptată doar din fișa aceea (paragraf comun
                    păstrat de curățare în altă fișă; vezi PROCEDURI, q085).
  motiv             doar la fara_raspuns: model absent / lipsește din fișă / alt producător / alt domeniu / procedură
  verificat         completat de om: da / nu (nu = de reformulat sau de scos)
  observatii        completat de om

Rulare: python scripts/genereaza_intrebari_test.py [--force | --adauga-proceduri]
"""
import argparse
import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import variante_bucati as vb  # noqa: E402

OUT = ROOT / "data" / "evaluare" / "intrebari_test.csv"
SEED = 2026
SEP = " || "          # separă fișele / fragmentele într-o celulă (rândurile de tabel conțin deja "|")
FISA_SEP = " :: "     # „<fișă> :: <fragment>”: sursă în plus, acceptată doar din fișa aceea (vezi PROCEDURI)

# un șablon pe atribut (eticheta din tabel); {m} = codul modelului
SABLOANE = {
    "camere": {
        "Illumination Distance": "Ce rază de iluminare IR are camera {m}?",
        "Focal Length": "Ce distanță focală are obiectivul camerei {m}?",
        "Image Sensor": "Ce senzor de imagine folosește camera {m}?",
        "Max. Resolution": "Care este rezoluția maximă a camerei {m}?",
        "Protection": "Ce grad de protecție are camera {m}?",
        "Power Consumption": "Cât consumă camera {m}?",
        "Operating Temperature": "În ce interval de temperatură funcționează camera {m}?",
        "Storage": "Ce opțiuni de stocare are camera {m}?",
        "WDR": "Ce WDR are camera {m}?",
        "Field of View": "Ce unghi de vizualizare are camera {m}?",
        "Lens Type": "Ce tip de obiectiv are camera {m}?",
        "Min. Illumination": "La ce iluminare minimă poate filma camera {m}?",
        "Built-in MIC": "Camera {m} are microfon încorporat?",
        "Network Port": "Ce port de rețea are camera {m}?",
        "Casing Material": "Din ce material e carcasa camerei {m}?",
        "Net Weight": "Cât cântărește camera {m}?",
    },
    "nvr": {
        "Access Channel": "Câte camere pot fi conectate la NVR-ul {m}?",
        "HDD Interface": "Câte hard diskuri suportă NVR-ul {m}?",
        "Decoding Capability": "Ce capacitate de decodare are NVR-ul {m}?",
        "Power Consumption": "Cât consumă NVR-ul {m}?",
        "Network Bandwidth": "Ce lățime de bandă are NVR-ul {m}?",
        "PoE": "Câte porturi PoE are NVR-ul {m}?",
        "Video Output": "Ce ieșiri video are NVR-ul {m}?",
        "Power Supply": "Cum se alimentează NVR-ul {m}?",
        "Alarm Input": "Câte intrări de alarmă are NVR-ul {m}?",
        "USB": "Câte porturi USB are NVR-ul {m}?",
        "Product Dimensions": "Ce dimensiuni are NVR-ul {m}?",
        "Resolution": "Ce rezoluții de cameră acceptă NVR-ul {m}?",
    },
    "switch": {
        "Ethernet Port": "Câte porturi Ethernet are switch-ul {m}?",
        "PoE Power": "Ce putere PoE oferă switch-ul {m}?",
        "Switching Capacity": "Ce capacitate de comutare are switch-ul {m}?",
        "Power Consumption": "Cât consumă switch-ul {m}?",
        "Operating Temperature": "La ce temperaturi funcționează switch-ul {m}?",
        "Optical Port": "Câte porturi optice are switch-ul {m}?",
        "Power Supply": "Ce alimentare folosește switch-ul {m}?",
        "Layer": "Switch-ul {m} este de nivel 2 sau de nivel 3?",
        "PoE Protocol": "Ce standarde PoE suportă switch-ul {m}?",
        "MAC Table Size": "Câte adrese MAC poate memora switch-ul {m}?",
        "Packet Forwarding Rate": "Ce rată de transfer a pachetelor are switch-ul {m}?",
    },
    "interfoane": {
        "Display": "Ce ecran are {m}?",
        "Screen": "Ce ecran are {m}?",
        "Camera": "Ce cameră are interfonul {m}?",
        "Power Supply": "Cum se alimentează {m}?",
        "Protection": "Ce grad de protecție are {m}?",
        "Network Port": "Ce port de rețea are {m}?",
        "Operating Temperature": "La ce temperaturi funcționează {m}?",
        "Storage": "Ce card de memorie acceptă {m}?",
        "Power Consumption": "Cât consumă {m}?",
        "Wi-Fi": "{m} are Wi-Fi?",
    },
}
PE_CATEGORIE = {"camere": 16, "nvr": 11, "switch": 9, "interfoane": 8}

# grupe întregi: (categorie, grupa din tabel, șablon, cele 2 rânduri-cheie)
GRUPE = [
    ("camere", "Port", "Ce porturi are camera {m}?", ["Audio Input", "Alarm Input"]),
    ("camere", "Intelligence", "Ce funcții inteligente are camera {m}?", ["IVS (Perimeter Protection)", "SMD"]),
    ("camere", "Environment", "În ce condiții de mediu poate fi folosită camera {m}?", ["Operating Temperature", "Operating Humidity"]),
    ("camere", "Lens", "Ce caracteristici are obiectivul camerei {m}?", ["Focal Length", "Max. Aperture"]),
    ("nvr", "Port", "Ce porturi are NVR-ul {m}?", ["USB", "HDD Interface"]),
    ("nvr", "AI", "Ce funcții AI are NVR-ul {m}?", ["AI by Recorder", "AI by Camera"]),
    ("nvr", "Alarm", "Ce tipuri de alarme are NVR-ul {m}?", ["General Alarm", "Anomaly Alarm"]),
    ("switch", "Hardware", "Ce porturi și ce alimentare are switch-ul {m}?", ["Ethernet Port", "Power Supply"]),
    ("switch", "Performance", "Ce performanțe de comutare are switch-ul {m}?", ["Switching Capacity", "Packet Forwarding Rate"]),
    ("switch", "General", "Ce dimensiuni și ce greutate are switch-ul {m}?", ["Net Weight", "Product Dimensions"]),
    ("interfoane", "Port", "Ce porturi are {m}?", ["Network Port", "Alarm Input"]),
    ("interfoane", "General", "Ce date generale (alimentare, mediu) are {m}?", ["Power Supply", "Operating Temperature"]),
]

# tehnologii descrise pe pagina 1; descrierea completă e păstrată într-o singură fișă (vezi boilerplate.py)
TEHNOLOGII = [
    ("Ce face tehnologia Smart Dual Light la camerele Dahua?", "Smart Dual Light technology adopts smart algorithm"),
    ("Ce este SMD Plus?", "Smart Motion Detection technology can categorize the targets"),
    ("Ce face funcția AI SSA la camerele Dahua?", "AI Scene Self-adaptation (AI SSA) adopts deep learning"),
    ("Cum funcționează protecția perimetrală (Perimeter Protection) la Dahua?", "Perimeter Protection technology"),
    ("Ce face funcția PoE Watchdog a switch-urilor Dahua?", "PoE watchdog function"),
    ("Ce este Quick Pick la Dahua?", "Quick Pick technology can enable users to quickly pick up"),
    ("La ce folosește AcuPick?", "industry-leading search technology"),
    ("Ce înseamnă Hi-PoE la switch-urile Dahua?", "supports maximum 60W output"),
]

FARA_RASPUNS = [
    ("model absent", "camere", "Ce rază IR are camera Dahua DH-SD49425XB-HNR?"),
    ("model absent", "camere", "Ce senzor are camera IPC-HFW1839TC-A-IL?"),
    ("model absent", "nvr", "Câte canale are NVR-ul DHI-NVR4416-16P-EI?"),
    ("model absent", "switch", "Câte porturi PoE are switch-ul DH-PFS3009-8ET1GT-96?"),
    ("model absent", "interfoane", "Ce ecran are monitorul VTH5422HW-W?"),
    ("model absent", "camere", "Ce distanță focală are camera IPC-HDBW3441R-ZS-S2?"),
    ("lipsește din fișă", "camere", "Cât costă camera IPC-HFW2549S-S-IL?"),
    ("lipsește din fișă", "nvr", "Ce garanție are NVR-ul NVR4208-EI?"),
    ("lipsește din fișă", "switch", "În ce țară este fabricat switch-ul CS4220-16GT-240?"),
    ("lipsește din fișă", "camere", "Când a fost lansată camera IPC-HFW3849T1-ZAS-PV-S5?"),
    ("lipsește din fișă", "nvr", "Care este cea mai nouă versiune de firmware pentru NVR5216-EI?"),
    ("lipsește din fișă", "interfoane", "Cât costă kitul de interfon DHI-KTD04?"),
    ("alt producător", "camere", "Ce rezoluție are camera Hikvision DS-2CD2143G2-I?"),
    ("alt producător", "nvr", "Câte canale are NVR-ul Uniview NVR302-16S?"),
    ("alt producător", "camere", "Ce rază IR are camera Axis P3245-V?"),
    ("alt domeniu", None, "Ce spune GDPR despre camerele de supraveghere de pe scara blocului?"),
    ("alt domeniu", None, "Cum configurez rețeaua Wi-Fi pe un router TP-Link?"),
    ("alt domeniu", None, "Cât costă instalarea unui sistem CCTV cu 4 camere?"),
]

# întrebări „cum fac...” (adăugate 2026-12-07, după „Am uitat parola la NVR / XVR / HCVR. Ce pot face?”, la care
# aplicația spunea că întrebarea e în afara domeniului). Fișele spun ce poate un echipament, nu cum se face ceva:
# unele întrebări au măcar o parte din răspuns în fișă, celelalte trebuie refuzate cu „nu am informații”.
#   cu răspuns în fișă: (categorie, întrebare, codul modelului, fragmentele care dovedesc răspunsul)
PROCEDURI = [
    ("switch", "Cum mă conectez prima dată la interfața switch-ului PFS4018-16P-250?", "PFS4018-16P-250",
     ["|System|IP Address :192.168.1.200/24|", "|System|Username / password: admin/admin|"]),
    ("switch", "Am uitat parola la switch-ul PFS4228-24P-370. Cum o pot reseta?", "PFS4228-24P-370",
     ["Support one-key recovery of IP address & user password"]),
    # fișa NVR4104-P-XXI are și un paragraf despre aplicația DMSS, dar curățarea (boilerplate.py) l-a păstrat întreg
    # doar în fișa NVR4108-4116HS-8P-4KS2, unde e identic; în NVR4104-P-XXI a rămas titlul. Îl acceptăm de acolo.
    ("nvr", "Cum pot vedea pe telefon camerele conectate la NVR-ul NVR4104-P-XXI?", "NVR4104-P-XXI",
     ["|Mobile Phone Access|Android; iOS|",
      ("NVR4108/4116HS-8P-4KS2", "The DMSS app is available on the iOS App Store and Google Play")]),
    ("nvr", "Cum pot adăuga în NVR-ul NVR5208-XI camere de la alți producători?", "NVR5208-XI",
     ["|Third-party Camera Access|ONVIF; Panasonic; Sony; Axis; Arecont; Pelco; Canon; Hanwha|"]),
    ("camere", "Cum se poate monta camera IPC-EBW5641-AS?", "IPC-EBW5641-AS",
     ["|Installation|Ceiling mount; wall mount; ground mount|"]),
    ("camere", "Cum resetez camera ITC413-PW4D-IZ1?", "ITC413-PW4D-IZ1", ["|Reset Button|Yes|"]),
    ("interfoane", "Cum se deschide ușa cu kitul de interfon DHI-KTD04?", "KTD04",
     ["|Unlock Mode|Card; password; remote unlock|"]),
]
#   fără răspuns în fișe (motiv „procedură”): pași de configurare și depanare
PROCEDURI_FARA_RASPUNS = [
    ("nvr", "Am uitat parola la NVR / XVR / HCVR. Ce pot face?"),
    ("nvr", "Cum resetez parola de administrator la NVR-ul NVR4208-EI?"),
    ("nvr", "Ce fac dacă NVR-ul NVR5216-EI nu mai pornește?"),
    ("camere", "De ce camera IPC-HDW3842EM-S nu mai apare în rețea?"),
    ("camere", "Cum schimb parola camerei IPC-HFW2449TL-S-LED-PRO?"),
]


def randuri_proceduri(corpus: dict) -> list[dict]:
    """Rândurile CSV pentru întrebările „cum fac...” (fără id): fișa după codul modelului, fragmentele verificate în fișă."""
    def fisa(cod):
        uris = [u for u, d in corpus.items() if vb.cod_model(d["title"]) == cod]
        assert len(uris) == 1, (cod, uris)
        return uris[0], vb.norm("\n".join(t for _, t in corpus[uris[0]]["pages"]))

    rows = []
    for cat, intrebare, cod, fragmente in PROCEDURI:
        uri, text = fisa(cod)
        raspuns = []
        for f in fragmente:
            if isinstance(f, tuple):   # (codul altei fișe, fragment): sursă acceptată doar din fișa aceea
                alt_uri, alt_text = fisa(f[0])
                assert vb.norm(f[1]) in alt_text, f
                raspuns.append(f"{alt_uri}{FISA_SEP}{f[1]}")
            else:
                assert vb.norm(f) in text, (cod, f)
                raspuns.append(f)
        rows.append({"tip": "procedura", "categorie": cat, "intrebare": intrebare, "fise": uri,
                     "raspuns": SEP.join(raspuns), "motiv": ""})
    for cat, intrebare in PROCEDURI_FARA_RASPUNS:
        rows.append({"tip": "fara_raspuns", "categorie": cat, "intrebare": intrebare, "fise": "", "raspuns": "",
                     "motiv": "procedură"})
    return rows


def adauga_proceduri():
    """Adaugă întrebările „cum fac...” la setul existent, fără să schimbe rândurile revizuite."""
    with OUT.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    existente = {r["intrebare"] for r in rows}
    noi = [r for r in randuri_proceduri(vb.incarca_corpus()) if r["intrebare"] not in existente]
    for r in noi:
        rows.append({"id": f"q{len(rows) + 1:03d}", **r, "verificat": "", "observatii": ""})
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"adăugate {len(noi)} întrebări „cum fac...” în {OUT.relative_to(ROOT)} (acum {len(rows)})")


def grupe_fisa(pages) -> dict[str, dict[str, str]]:
    """{grupă: {etichetă: rândul întreg}} din rândurile de tabel ale unei fișe (|Lens|| deschide grupa Lens)."""
    out, grupa = {}, None
    for _, t in pages:
        for line in t.splitlines():
            if not line.startswith("|") or set(line.strip()) <= set("|-: "):
                continue
            c = vb._celule(line)
            if len(c) >= 2 and c[0][:1].isalpha() and not any(c[1:]):
                grupa = c[0]
            elif grupa and len(c) >= 2 and c[0] and c[1] and not any(c[2:]):
                out.setdefault(grupa, {})[c[0]] = line.strip()
    return out



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="suprascrie setul existent (pierzi revizuirea!)")
    p.add_argument("--adauga-proceduri", action="store_true", help="adaugă întrebările „cum fac...” la setul existent")
    args = p.parse_args()
    if args.adauga_proceduri:
        return adauga_proceduri()
    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT.relative_to(ROOT)} există deja (revizuit de om). Folosește --force doar dacă vrei o ciornă nouă.")

    corpus = vb.incarca_corpus()
    rng = random.Random(SEED)
    rows, folosite = [], set()

    def adauga(tip, cat, intrebare, fise, raspuns):
        rows.append({"id": f"q{len(rows) + 1:03d}", "tip": tip, "categorie": cat or "", "intrebare": intrebare,
                     "fise": SEP.join(fise), "raspuns": SEP.join(raspuns), "motiv": "", "verificat": "",
                     "observatii": ""})

    # 1. un rând: fișe diferite, atribute diferite pe cât posibil
    for cat, n in PE_CATEGORIE.items():
        uris = sorted(u for u, d in corpus.items() if d["category"] == cat)
        rng.shuffle(uris)
        etichete_folosite: dict[str, int] = {}
        for u in uris:
            if sum(r["tip"] == "rand" and r["categorie"] == cat for r in rows) >= n:
                break
            randuri = vb.randuri_tabel(corpus[u]["pages"])
            numar = {}
            for e, _, _ in randuri:
                numar[e] = numar.get(e, 0) + 1
            valori = {e: line.strip() for e, v, line in randuri if numar[e] == 1 and len(v) >= 2}
            cand = [e for e in SABLOANE[cat] if e in valori]
            if not cand:
                continue
            cand.sort(key=lambda e: (etichete_folosite.get(e, 0), rng.random()))   # atributele mai puțin folosite întâi
            e = cand[0]
            etichete_folosite[e] = etichete_folosite.get(e, 0) + 1
            m = vb.cod_model(corpus[u]["title"])
            adauga("rand", cat, SABLOANE[cat][e].format(m=m), [u], [valori[e]])
            folosite.add(u)

    # 2. grupe: o fișă (nefolosită încă) care are grupa și ambele rânduri-cheie
    for cat, grupa, sablon, chei in GRUPE:
        uris = sorted(u for u, d in corpus.items() if d["category"] == cat and u not in folosite)
        rng.shuffle(uris)
        for u in uris:
            g = grupe_fisa(corpus[u]["pages"]).get(grupa, {})
            if all(k in g for k in chei):
                adauga("grupa", cat, sablon.format(m=vb.cod_model(corpus[u]["title"])), [u], [g[k] for k in chei])
                folosite.add(u)
                break
        else:
            print(f"  (nicio fișă cu grupa {grupa} și rândurile {chei} în {cat})")

    # 3. tehnologii: orice fișă care conține fragmentul
    for intrebare, fragment in TEHNOLOGII:
        adauga("tehnologie", "", intrebare, ["*"], [fragment])

    # 4. fără răspuns
    for motiv, cat, intrebare in FARA_RASPUNS:
        adauga("fara_raspuns", cat, intrebare, [], [])
        rows[-1]["motiv"] = motiv

    # 5. „cum fac...” (la sfârșit, ca id-urile de mai sus să rămână cele din setul revizuit)
    for r in randuri_proceduri(corpus):
        adauga(r["tip"], r["categorie"], r["intrebare"], r["fise"].split(SEP) if r["fise"] else [],
               r["raspuns"].split(SEP) if r["raspuns"] else [])
        rows[-1]["motiv"] = r["motiv"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:      # utf-8-sig: Excel citește diacriticele
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    tipuri = {}
    for r in rows:
        tipuri[r["tip"]] = tipuri.get(r["tip"], 0) + 1
    print(f"scris {OUT.relative_to(ROOT)}: {len(rows)} întrebări {tipuri}")


if __name__ == "__main__":
    main()
