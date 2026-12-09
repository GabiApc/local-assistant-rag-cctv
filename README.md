# Kemi: asistent RAG local pentru fișe tehnice CCTV

Kemi răspunde în română la întrebări tehnice despre echipamente de supraveghere video (camere IP, NVR-uri,
switch-uri PoE, videointerfoane), pe baza fișelor tehnice ale producătorului. Fiecare răspuns trimite la documentul
și la pagina de unde vine informația. Când informația nu e în documente, Kemi spune asta, în loc să inventeze.
Totul rulează local, în Docker: LLM-ul și reranking-ul pe GPU, baza de date în PostgreSQL + pgvector.

Proiectul are trei părți:
1. **modelul antrenat**: un clasificator de text care recunoaște categoria de produs (camere / interfoane / nvr / switch),
   ales dintre 5 variante ([notebook-ul 05](notebooks/05_clasificator.ipynb));
2. **aplicația RAG**: căutare (embeddings + BM25 + reranker) și generare cu un LLM local, cu interfață web;
3. **evaluarea**: seturi de întrebări verificate de om și metrici pentru căutare, refuz și răspunsuri. Fiecare setare
   a aplicației e aleasă pe baza unei măsurători ([notebook-urile 01–04](notebooks/)).

**Pe scurt**

| | rezultat |
|---|---|
| date | 202 fișe tehnice Dahua (PDF) → 1.750 de chunks de text, 4 categorii |
| clasificatorul ales | bge-m3 + Logistic Regression: F1 macro 0,94 pe familii de produse nevăzute la training; 90% corect pe întrebările în română (cel mai bun model TF-IDF: 73%; o regulă fără ML pe codul de model: 96%) |
| căutarea | chunk-ul corect pe primul loc la 62% din întrebările în română (inițial 30%) și între primele 5 la 96% (inițial 79%) |
| răspunsurile | 83% complete și cu sursa corectă (inițial 73%), niciun număr inventat; 22 din 23 de întrebări fără răspuns refuzate, niciun refuz greșit |
| timpul | 2,7 s pe răspuns (mediana), pe un laptop cu placă NVIDIA de 12 GB |

---

## 1. Problema și contextul de business

**Contextul.** O firmă care vinde și instalează sisteme de supraveghere lucrează cu sute de produse de la același
producător. La fiecare ofertă sau intervenție, tehnicienii și vânzătorii caută aceleași lucruri în fișele tehnice: câte
camere suportă un NVR, cât consumă o cameră pe PoE, ce buget PoE are un switch, ce grad de protecție are un post de
exterior. Fișele sunt PDF-uri în engleză, pe două coloane, cu tabele lungi. Căutarea durează minute, iar o valoare citită
din fișa altui model (fișele modelelor din aceeași serie diferă prin câteva cifre) duce la echipament greșit pe șantier.

**Problema.** Două probleme de învățare automată, legate între ele:
- **clasificare de text** (modelul antrenat al proiectului): în ce categorie de produs e un chunk de text, o întrebare
  sau un document întreg? Clasificatorul propune categoria când se adaugă un document nou în aplicație;
- **întrebări și răspunsuri din documente (RAG)**: găsim chunk-urile de fișă relevante pentru întrebare, iar un LLM local
  formulează răspunsul doar din ele, cu trimiteri la sursă.

**Impactul așteptat.**
- răspuns în câteva secunde, în română, cu documentul și pagina, ca omul să poată verifica valoarea;
- refuz explicit când informația nu e în fișe („Nu am documentația pentru...”), în loc de o valoare inventată;
- totul rulează local: documentele și întrebările nu ies din firmă și nu există costuri de API.

## 2. Datele

**Sursa.** 202 fișe tehnice Dahua, publice, în format PDF:
- 177 de pe [kmw.ro](https://www.kmw.ro), distribuitor Dahua în România. Lista de produse e făcută cu
  [`scripts/kmw_lista_produse.py`](scripts/kmw_lista_produse.py), iar descărcarea cu
  [`scripts/kmw_descarca_fise.py`](scripts/kmw_descarca_fise.py);
- 16 de pe site-ul producătorului ([dahuasecurity.com](https://www.dahuasecurity.com));
- 9 de la alți distribuitori Dahua (tssgroup.cz, lsc.com.au).

**Linkul public al fiecărui document e în [`data/manifest.csv`](data/manifest.csv)** (coloana `source_url`). PDF-urile
nu sunt incluse în repository (drepturi de autor). Am păstrat doar produse cu documentație oficială Dahua. După verificare,
12 documente au fost scoase: fișe în portugheză, dubluri identice și o fișă care descria alt model (lista, cu motivul
fiecăruia, e în `EXCLUSE`, în `kmw_descarca_fise.py`).

**De ce nu un dataset de pe Kaggle.** Nu există un set public de fișe tehnice pentru echipamente de securitate, iar
aplicația trebuie să răspundă din documentele reale ale producătorului. Am construit deci setul nostru, din documente
publice. Exemplele clasificatorului nu sunt cele 202 fișe, ci cele **1.750 de chunks de text** în care sunt împărțite.

**Ce conține.**

| categorie | fișe | chunks | din chunks |
|---|---:|---:|---:|
| camere (IP) | 105 | 1.034 | 59% |
| nvr (înregistratoare video) | 42 | 409 | 23% |
| switch (rețea, PoE) | 34 | 213 | 12% |
| interfoane (posturi de exterior și de interior) | 21 | 94 | 5% |
| **total** | **202** | **1.750** | |

200 de fișe sunt în engleză și 2 în română (traduceri ale distribuitorului, detectate automat la ingestie).

**Manifestul** ([`data/manifest.csv`](data/manifest.csv), separator `;`, 8 coloane, un rând pe document):

| coloană | semnificație |
|---|---|
| `source_type` | `pdf` sau `web` |
| `uri` | calea fișierului în `data/raw/` (sau URL-ul, pentru o pagină web) |
| `source_url` | linkul public de unde a fost luat documentul |
| `title` | codul modelului (ex. `DH-IPC-HDBW2449E-S-IL`) |
| `vendor` | producătorul (Dahua) |
| `category` | categoria de produs: **eticheta clasificatorului** |
| `doc_type` | tipul documentului (aici, toate sunt `fisa_tehnica`) |
| `language` | `en` / `ro` |

**Chunk-urile** (tabelul `chunks`, [`db/init.sql`](db/init.sql)): documentul, secțiunea (grupa din tabelul de specificații,
ex. „Network”, „Port”), contextul `Fișă (Producător) · Secțiune`, paginile, textul, numărul de cuvinte și embedding-ul
bge-m3 (1.024 de numere).

**Seturile de evaluare** ([`data/evaluare/`](data/evaluare/)), scrise pe baza fișelor și verificate de om, rând cu rând:

| fișier | conținut |
|---|---|
| `intrebari_test.csv` | 94 de întrebări în română: 71 cu răspuns (un rând de tabel, o grupă, o tehnologie, „cum fac...”) și 23 fără răspuns (model absent, valoare care lipsește din fișă, alt producător, alt domeniu, procedură) |
| `intrebari_continuare.csv` | 12 conversații de două replici („Și cât consumă?”, după o întrebare despre un model) |
| `intrebari_comunicare.csv` | 16 mesaje: politețe („mulțumesc”), întrebări da/nu, alte mărci |

Coloanele: `id; tip; categorie; [istoric;] intrebare; fise; raspuns; motiv; verificat; observatii`. `fise` = fișa (fișele)
care conțin răspunsul; `raspuns` = rândul de tabel cu valoarea corectă; `motiv` = de ce o întrebare nu are răspuns.
Pentru teste pe un set mare mai avem 1.000 de întrebări generate automat, în engleză, din rândurile tabelelor
([`scripts/variante_bucati.py`](scripts/variante_bucati.py)).

## 3. Explorarea datelor (EDA)

EDA-ul setului pe care învață clasificatorul e în [notebook-ul 05, secțiunea 2](notebooks/05_clasificator.ipynb).
Bilanțul corpusului după extragere și curățare e în [notebook-ul 01, secțiunea 8](notebooks/01_date_extragere_curatare.ipynb).
Fiecare document, cu scorul de calitate al extragerii, se vede și în pagina **Date** a aplicației. Sub tabelul documentelor,
secțiunea **Analiza datelor** arată aceleași analize ca nb 05 §2, calculate din baza de date la deschiderea paginii
([`backend/app/eda.py`](backend/app/eda.py), `GET /api/documents/stats`): se actualizează când adaugi sau ștergi documente.
Cuvintele chi² și procentele etichetelor sunt identice cu cele din notebook. Harta PCA folosește embeddings din căutare
(titlu + secțiune + text), deci procentul de variație diferă puțin. Etichetele și cuvintele ignoră categoriile cu mai puțin
de 5 documente.

| secțiunea din nb 05 | ce arată |
|---|---|
| 2.1 | manifestul: primele rânduri, `info()`, missing values (niciuna), limbi |
| 2.2 | chunk-urile: primele rânduri, `describe()`, missing values; **grafic**: fișe și chunks pe categorie |
| 2.3 | **histograma** lungimii chunk-urilor și **boxplot** pe categorie |
| 2.4 | **grafic**: ce parte din chunks sunt tabel, text sau mixt, pe categorie |
| 2.5 | **heatmap**: ce etichete de specificații are fiecare categorie („missing values” ale fișelor) |
| 2.6 | **grafic**: cuvintele care deosebesc categoriile (chi²) |
| 2.7 | **PCA** pe embeddings bge-m3, colorat pe categorie |

**Ce am observat:**
- **clasele sunt dezechilibrate**: 59% din chunks sunt de la camere și doar 5% de la interfoane. Un model care răspunde
  mereu „camere” are deja accuracy 59%, deci metrica principală e **F1 macro**, iar LogReg și SVM folosesc
  `class_weight="balanced"`;
- chunk-urile sunt mai ales **tabele de specificații** (51–68% din chunks, în funcție de categorie). Mediana e de ~107 cuvinte
  și niciuna nu trece mult de limita de 250;
- rândurile generale (temperatura de funcționare, consumul, alimentarea) apar la toate categoriile și nu le deosebesc.
  Fiecare categorie are însă etichete proprii (Image Sensor la camere, HDMI/USB la NVR-uri, Switching Capacity la switch-uri).
  **Interfoanele împrumută etichete de cameră** (jumătate au „Day/Night”): e prima explicație a confuziilor camere ↔ interfoane;
- cuvintele care deosebesc categoriile au sens (illuminator, DORI; VTO, unlock; channels, playback; PoE, SFP), dar **toate sunt
  în engleză**, iar întrebările utilizatorilor sunt în română;
- în PCA (2 dimensiuni, ~21% din variație) categoriile se suprapun, iar fișele-surori formează grupuri strânse. De aceea
  împărțim datele pe **familii de produse** (secțiunea 4).

## 4. Preprocesarea

Codul e în [`backend/app/ingestion/`](backend/app/ingestion/). Același cod e folosit de aplicație și de notebook-uri,
care explică fiecare pas cu măsurători pe documentele reale.

| pas | ce facem | de ce / dovada | notebook |
|---|---|---|---|
| Extragere | PDF → Markdown cu `pymupdf4llm`; motorul nostru `columns` împarte întâi paginile pe două coloane | tabelele rămân rânduri `\|Etichetă\|Valoare\|`; 99,6% din cuvinte și 99,7% din numere regăsite, nicio fișă sub 97% (cu metoda standard: 55 de fișe sub 97%) | [01](notebooks/01_date_extragere_curatare.ipynb) |
| Curățare | caractere care arată la fel dar diferă, rânduri de tabel rupte, celule unite, `<br>` în codurile de model, antete și subsoluri repetate, numere de pagină | codurile de model rămân întregi, deci pot fi căutate; se pierde ~1,3% din cuvinte, aproape tot subsolul cu adresa site-ului | [01](notebooks/01_date_extragere_curatare.ipynb) |
| Paragrafe repetate | textul legal e scos; descrierile tehnologiilor comune rămân într-o singură fișă | ~15% din corpus era text repetat de zeci de ori | [01](notebooks/01_date_extragere_curatare.ipynb) |
| Chunks | tăiem doar între blocuri (paragraf, tabel, listă); grupele tabelului de specificații devin secțiuni; max. 250 de cuvinte; overlap din propoziții întregi | 0 rânduri de tabel rupte (fereastra fixă: 158); căutarea hibridă: MRR +0,04 față de varianta anterioară | [02](notebooks/02_chunks.ipynb) |
| Context | `Fișă (Producător) · Secțiune`, lipit de fiecare chunk în embedding, în BM25 și în prompt | fișele-surori au rânduri identice: chunk-ul corect e găsit la 99% din întrebări cu context și la 55% fără | [02](notebooks/02_chunks.ipynb) |
| Embeddings | bge-m3 (1.024 de numere, multilingv) pe context + text, salvate în pgvector | aceeași reprezentare pentru întrebările în română și fișele în engleză | [03](notebooks/03_evaluare_cautare.ipynb) |

**Pentru clasificator** ([nb 05, secțiunile 3 și 3.1](notebooks/05_clasificator.ipynb)):
- intrarea e **doar textul chunk-ului, fără context**: titlul fișei e codul modelului (`IPC-…`, `NVR…`), care ar da categoria
  „gratis”, iar comparația dintre modele n-ar mai spune nimic;
- TF-IDF trece textul la litere mici, scoate diacriticele și punctuația și îl împarte în cuvinte sau în secvențe de caractere.
  bge-m3 are tokenizer-ul lui. Padding-ul și `StandardScaler` nu sunt necesare: ambele reprezentări dau vectori de lungime
  fixă, deja normalizați;
- **împărțirea pe familii de produse** (`GroupKFold`, 5 runde): în fiecare rundă, 80% din familii sunt la training și 20%
  la test, deci o fișă și „surorile” ei nu ajung niciodată de ambele părți. O împărțire la întâmplare ar fi umflat scorul
  (F1 macro 0,983 față de 0,959). Întrebările în română sunt un al doilea test, separat.

## 5. Modelele

### 5.1 Clasificatorul de categorie (modelul antrenat)

| model | reprezentarea textului | de ce l-am încercat |
|---|---|---|
| cea mai frecventă clasă | – | bază de comparație: scorul unui model care nu învață nimic |
| TF-IDF + Naive Bayes | TF-IDF pe cuvinte (1-2 grame) sau secvențe de 3-5 caractere | modelul clasic pentru text, rapid |
| TF-IDF + Logistic Regression | la fel | model liniar, dă probabilități |
| TF-IDF + SVM liniar | la fel | de obicei cel mai bun model liniar pe TF-IDF |
| bge-m3 + Logistic Regression | embeddings bge-m3, aceleași ca în căutare | multilingv: întrebările sunt în română, fișele în engleză |
| regula pe codul de model (doar pe întrebări) | prefixul codului (`IPC` → camere, `NVR` → nvr, `PFS` → switch, `VTO` → interfoane), altfel cuvântul de tip | bază fără ML: arată cât aduce un model când categoria e scrisă în întrebare |

**Modelul ales: bge-m3 + Logistic Regression (`C` = 100)**, pentru că:
- pe chunks e la egalitate cu modelele TF-IDF (diferențele sunt sub variația dintre runde);
- pe **întrebările în română** e clar cel mai bun dintre modelele antrenate: 90% față de 73%. Regula pe cod e mai bună
  pe întrebările cu cod (96%), dar nu se aplică acolo unde e nevoie de un model: documente întregi și întrebări fără cod;
- în aplicație costă aproape nimic: embedding-ul bge-m3 al textului se calculează oricum pentru căutare;
- se exportă ca o matrice și un vector ([`models/clasificator_categorie.json`](models/clasificator_categorie.json)), deci
  backend-ul îl folosește doar cu numpy ([`backend/app/classifier.py`](backend/app/classifier.py)).

**Unde e folosit:** în pagina **Date → Adaugă document**. Aplicația citește documentul, îl împarte în chunks, iar votul
majoritar al chunk-urilor propune categoria (`POST /api/documents/suggest-category`). Omul o confirmă.
Înainte, aplicația verifică dacă documentul seamănă cu fișele de training: pentru fiecare chunk, cosinusul cu cel mai
apropiat chunk de training; scorul documentului e mediana. Sub prag (ales ca să treacă 99% din fișele cunoscute,
validate pe familii), nu propune nicio categorie. Pe 29 de documente noi: respinge toate cele 6 pagini fără legătură
(probabilitatea modelului le-ar fi lăsat pe 5 să treacă) și recunoaște toate cele 8 camere din familii noi, dar lasă să
treacă 9 din 14 fișe Dahua din alte categorii ([nb 05, secțiunea 6.1](notebooks/05_clasificator.ipynb);
[`scripts/documente_necunoscute.py`](scripts/documente_necunoscute.py)).
**Unde nu e folosit:** ca filtru în căutare. Am măsurat: nici categoria corectă nu îmbunătățește căutarea, iar cea prezisă
scoate fișa bună din căutare când greșește (MRR 0,656 → 0,597; [nb 05, secțiunea 8](notebooks/05_clasificator.ipynb)).

### 5.2 Componentele RAG (modele pre-trained, folosite fără training)

| componentă | model / metodă | rolul | de ce |
|---|---|---|---|
| embeddings | **bge-m3** (Ollama) | căutare după sens | multilingv (română/engleză), rulează local |
| căutare după cuvinte | **BM25** (în [`retrieval.py`](backend/app/retrieval.py), `k1` = 0,5, `b` = 0,3) | prinde codurile de model exacte | căutarea după sens confundă fișele-surori |
| combinare | **RRF** ponderat (lista BM25 cu greutatea 0,25) | unește cele două liste de candidați | pe română, BM25 vede aproape doar codul modelului |
| reranking | **bge-reranker-v2-m3** (cross-encoder, llama.cpp) | citește întrebarea împreună cu fiecare dintre primii 20 de candidați | MRR 0,66 → 0,77 pe întrebările în română |
| LLM | **qwen3.5:9b** (Ollama, temperatura 0) | formulează răspunsul din cele 5 chunks, cu citări [n] | încape în 12 GB VRAM alături de bge-m3 și reranker (10,1 GB folosiți); comparat cu qwen3.5:4b |
| reguli înainte de LLM | cod ([`rag.py`](backend/app/rag.py)) | refuz direct pentru coduri de model absente și pentru alte mărci, răspuns fix la politețe, modelul luat din conversație la „Și cât consumă?” | rapide și deterministe |

## 6. Training

Training-ul clasificatorului e în [`scripts/clasificator.py`](scripts/clasificator.py) și e explicat în
[nb 05, secțiunile 3–4](notebooks/05_clasificator.ipynb).

- **Date:** 1.750 de chunks; eticheta = categoria fișei; grupul = familia de produs (100 de familii, ex. `IPC-HDBW24`, `NVR54`).
- **Nested cross-validation:** bucla exterioară (`GroupKFold`, 5 runde) măsoară scorul. Bucla interioară (`GridSearchCV`,
  3 runde, doar pe datele de training ale rundei) alege parametrii: `alpha` / `C` și analizorul (cuvinte sau caractere),
  după F1 macro. Fiecare model e un `Pipeline` scikit-learn (reprezentare + clasificator).
- **Monitorizarea** (graficele din nb 05, secțiunea 4.1, și din pagina **Clasificator**):
  - **loss-ul pe iterații** (Logistic Regression pe bge-m3): log loss pe training 1,09 → 0,01, pe validation 1,10 → 0,17.
    Se stabilizează după ~50 de iterații, iar pe validation nu urcă din nou. F1 pe validation: 0,50 → 0,92;
  - **learning curve**: F1 pe validation ~0,83 cu 5% din familii, 0,94 (bge-m3) și 0,96 (TF-IDF) cu toate. Pe training,
    F1 e 1 la orice mărime: modelele „știu” perfect chunk-urile văzute, deci contează doar scorul pe familii nevăzute.
- **Modelul final** e antrenat pe toate chunk-urile, cu parametrii aleși, și exportat pentru aplicație.

## 7. Evaluarea

### 7.1 Clasificatorul ([nb 05, secțiunea 5](notebooks/05_clasificator.ipynb))

Confusion matrix pentru bge-m3 + LogReg. Fiecare chunk e prezis în runda în care a fost la test.
Pe rânduri e categoria adevărată, pe coloane cea prezisă:

| adevăr \ prezis | camere | interfoane | nvr | switch |
|---|---:|---:|---:|---:|
| **camere** | **1.009** | 14 | 8 | 3 |
| **interfoane** | 5 | **86** | 1 | 2 |
| **nvr** | 8 | 1 | **399** | 1 |
| **switch** | 1 | 0 | 0 | **212** |

| categorie | precision | recall | F1 | chunks |
|---|---:|---:|---:|---:|
| camere | 0,99 | 0,98 | 0,98 | 1.034 |
| interfoane | 0,85 | 0,91 | 0,88 | 94 |
| nvr | 0,98 | 0,98 | 0,98 | 409 |
| switch | 0,97 | 1,00 | 0,98 | 213 |
| **accuracy 0,975** | | | **F1 macro 0,944 ± 0,038** | |

**Ce înseamnă metricile, pe exemplul interfoanelor:**
- **accuracy**: din toate chunk-urile, câte au primit categoria corectă (97,5%). La clase dezechilibrate înșală: modelul
  care spune mereu „camere” are 59%;
- **precision** (0,85): din cele 101 chunks numite „interfoane”, 86 chiar sunt. Celelalte 15 vin mai ales de la camere;
- **recall-ul** (0,91): din cele 94 de chunks de interfon, modelul le-a găsit pe 86;
- **F1**: media armonică dintre precision și recall. E mare doar dacă amândouă sunt mari;
- **F1 macro**: media F1 pe cele 4 categorii, fiecare cu aceeași greutate. Interfoanele (5% din date) contează cât camerele.

**Analiza erorilor.** Chunk-urile greșite sunt mai ales cele fără o categorie clară: descrieri de tehnologii comune camerelor
și NVR-urilor (Smart Codec, WizSense) și rânduri generale (temperatură, greutate, certificări). Camerele de interfon au
senzor, obiectiv și IR, ca o cameră. La nivel de document (votul chunk-urilor), 201 din 202 fișe sunt corecte. Singura greșită
e `VDKP01-WG`, o sonerie video Wi-Fi cu cameră 2K. Pe cele 83 de întrebări în română cu categorie: 90% corecte, 81% fără
codul modelului, 54% fără cod și fără tipul produsului. Exemplu de greșeală: „Ce grad de protecție are KTX03?” → camere (0,91).

### 7.2 Căutarea ([nb 03](notebooks/03_evaluare_cautare.ipynb))

- **Hit@k**: la ce parte din întrebări un chunk corect e între primele k rezultate;
- **MRR@10**: media lui 1 / locul primului chunk corect (1 = mereu prima; 0,5 = în medie a doua; 0 dacă nu e în primele 10).

Intervalele de încredere (95%) sunt calculate prin bootstrap și sunt în notebook și în pagina **Evaluare**.

| metodă | RO: MRR@10 | RO: Hit@1 | RO: Hit@5 | EN: MRR@10 | EN: Hit@1 | EN: Hit@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25, parametrii inițiali | 0,26 | 0,07 | 0,46 | 0,59 | 0,43 | 0,81 |
| BM25, parametrii noi | 0,31 | 0,13 | 0,52 | 0,86 | 0,76 | 0,98 |
| dense (bge-m3) | 0,62 | 0,44 | 0,85 | 0,76 | 0,63 | 0,93 |
| hibrid, inițial | 0,51 | 0,30 | 0,79 | 0,78 | 0,66 | 0,93 |
| hibrid, setările noi | 0,66 | 0,48 | 0,89 | 0,82 | 0,71 | 0,96 |
| **hibrid + reranker (aplicația)** | **0,77** | **0,62** | **0,96** | **0,91** | **0,86** | **0,98** |

RO = cele 71 de întrebări cu răspuns, în română; EN = cele 1.000 de întrebări generate automat, în engleză.

**Ce am aflat:** pe română, hibridul inițial era **sub** căutarea după sens. BM25 potrivește aproape doar codul modelului
(cuvintele românești nu apar în fișele englezești), iar cu vot egal împingea în jos chunk-ul bun. Remediile (greutatea BM25,
parametrii `k1`/`b`, fără limită de chunks pe fișă) și rerankerul au fost măsurate pe ambele seturi înainte de a intra în aplicație.

### 7.3 Refuzul ([nb 04, secțiunea 2](notebooks/04_evaluare_raspunsuri.ipynb))

| adevăr \ aplicația | refuză | răspunde |
|---|---:|---:|
| **fără răspuns în fișe** (23) | **22** | 1 |
| **cu răspuns** (71) | 0 | **71** |

Clasa pozitivă e „refuz”. **Precision 1,00** (niciun refuz greșit), **recall 0,96**, F1 0,98, accuracy 0,99.
Singura întrebare care nu e refuzată (q093) primește un răspuns parțial, cu citări. Regula „codul de model nu apare în
documente” refuză înainte de căutare, în câteva milisecunde, fără alarme false.

### 7.4 Răspunsurile ([nb 04](notebooks/04_evaluare_raspunsuri.ipynb))

Notarea e automată, după reguli, fără un al doilea LLM ca judecător:
- **în prompt**: un chunk corect e între cele 5 trimise la LLM;
- **citare corectă**: răspunsul citează [n] un chunk corect;
- **corect cu sursă**: toate cifrele valorii de referință apar în răspuns **și** citarea e corectă (cele 48 de întrebări cu valoare numerică);
- **cifre inventate**: cifre care nu apar nici în întrebare, nici în chunk-urile trimise;
- **clarificare inutilă**: răspunsul întreabă „Ai în minte un model anume?”, deși întrebarea conține codul modelului.

| configurația | în prompt | citare corectă | corect cu sursă | cifre inventate | clarificare inutilă |
|---|---:|---:|---:|---:|---:|
| inițial (căutarea inițială, qwen3.5:4b) | 79% | 77% | 73% | 0 | 18% |
| căutarea nouă, fără reranker, 4B | 89% | 87% | 77% | 0 | 0% |
| + reranker, 4B | 96% | 94% | 81% | 0 | 0% |
| **+ qwen3.5:9b (aplicația)** | **96%** | **92%** | **83%** | **0** | **0%** |

- inițial → aplicația, la „corect cu sursă”: +0,10, cu intervalul [0,00; +0,21], la limita semnificației;
- conversațiile („Și cât consumă?”): chunk-ul corect în prompt la 8 din 8 (inițial 2 din 8), corecte cu sursă 6 din 8 (inițial 1 din 8);
- comunicarea: răspuns potrivit la politețe 10 din 10 (inițial 2 din 10), alte mărci refuzate 3 din 3, da/nu corect 3 din 3;
- timpul: 2,7 s pe răspuns (mediana), 3,6 s (percentila 90).

## 8. Comparația și alegerea finală

### Clasificatorul

| model | accuracy | F1 macro (chunks) | fișe corecte (vot) | întrebări RO | întrebări RO fără cod |
|---|---:|---:|---:|---:|---:|
| cea mai frecventă clasă | 0,59 | 0,20 ± 0,04 | – | 37% | 37% |
| TF-IDF + Naive Bayes | 0,98 | 0,95 ± 0,04 | 200 / 202 | 73% | 41% |
| TF-IDF + LogReg | 0,98 | 0,96 ± 0,04 | 200 / 202 | 69% | 60% |
| TF-IDF + SVM | 0,98 | 0,96 ± 0,04 | 199 / 202 | 58% | 58% |
| **bge-m3 + LogReg (ales)** | **0,97** | **0,94 ± 0,04** | **201 / 202** | **90%** | **81%** |
| regula pe cod (fără ML) | – | – | – | 96% | 82% |
| regula, altfel bge-m3 | – | – | – | 99% | 90% |

Pe chunks (text în engleză, ca la training), toate cele 4 modele sunt la egalitate. Diferența apare pe întrebările în
română: TF-IDF cunoaște doar cuvintele văzute la training, iar bge-m3 pune texte cu același sens, în limbi diferite,
aproape unul de altul („Cât consumă?” lângă „Power Consumption”). **Alegerea finală: bge-m3 + LogReg.**

Baseline-ul fără ML ([nb 05, secțiunea 7.1](notebooks/05_clasificator.ipynb)) citește prefixul codului de model din întrebare,
cu tabelul prefix → categorie numărat din titlurile fișelor, fără familia produsului întrebat. Pe întrebările întregi
răspunde la 80 din 83 și nu greșește niciuna; când tace, decide bge-m3: 99% (+8 puncte față de bge-m3 singur, interval
[+0,02; +0,15]). Când codul e scris în întrebare, nu are rost să-l ghicim. Modelul contează unde nu există cod: întrebările
fără cod (54% fără cod și fără tipul produsului) și documentele întregi. Regula nu se aplică pe chunks, care n-au codul
de model, de aceea are „–” pe primele coloane.

### Aplicația: ce am schimbat și pe ce bază

| setarea | înainte | acum | dovada | unde |
|---|---|---|---|---|
| limita de chunks din aceeași fișă | 3 | fără limită | toate întrebările cer o singură fișă; limita scotea din prompt chunks ale fișei corecte | nb 03, 5.1 |
| greutatea BM25 în RRF | 1 | 0,25 | pe română, BM25 împingea în jos chunk-ul bun găsit de bge-m3 | nb 03, 5.2 |
| parametrii BM25 (`k1`, `b`) | 1,5 și 0,75 | 0,5 și 0,3 | codul repetat și chunk-urile scurte nu mai câștigă din oficiu | nb 03, 5.3 |
| mărimea chunk-urilor | 250 de cuvinte | 250 | 150 nu aduce nimic pe întrebările în română | nb 03, 5.5 |
| reranking-ul | – | bge-reranker-v2-m3, primii 20 | MRR 0,66 → 0,77 (RO), 0,82 → 0,91 (EN) | nb 03, 5.6 |
| LLM-ul | qwen3.5:4b | qwen3.5:9b | niciun refuz greșit (4B: 2), compară corect la da/nu; diferențele de notă (+0,02 corect cu sursă) nu sunt sigure statistic | nb 04 |
| refuzul pentru modele necunoscute | lăsat la LLM | înainte de căutare | instant și fără alarme false | nb 03, 6; nb 04, 2 |
| continuările („la el”) | căutare doar după întrebare | modelul luat din conversație | chunk-ul corect în prompt: 2 din 8 → 8 din 8 | nb 04, 4 |
| politețe, alte mărci, da/nu | – | răspuns fix la politețe; reguli în prompt | politețe potrivită: 2 din 10 → 10 din 10 | nb 04, 5 |
| clasificatorul ca filtru în căutare | – | **nefolosit** | nici categoria corectă nu ajută (nici „regula, altfel bge-m3”, 99% corectă); cea prezisă pierde fișa bună când greșește | nb 05, 8 |

## Limite

- doar fișe tehnice Dahua și 4 categorii. Fără manuale, la întrebări de tip „cum resetez...” aplicația dă doar ce scrie în
  fișă sau refuză;
- seturile de întrebări sunt mici (94 + 12 + 16) și vin din șabloane: sunt verificate de om, dar nu reformulate liber;
- notarea răspunsurilor verifică cifrele și citarea, nu și formularea. Valorile fără cifre („Yes”) nu sunt notate automat;
- diferența dintre qwen3.5:4b și qwen3.5:9b nu e sigură statistic pe 48 de întrebări;
- clasificatorul știe doar cele 4 categorii. Un document fără legătură e oprit de verificarea de asemănare, dar o fișă
  Dahua din altă categorie (alarmă, control acces, monitor) trece de obicei și primește una dintre cele 4 (9 din 14 în
  test). De aceea categoria e doar propusă, iar omul o confirmă;
- la „camera recomandată de tine”, când răspunsul anterior a numit o familie de produse fără cod de model: 1 din 3 conversații corecte;
- e nevoie de o placă NVIDIA cu ~12 GB VRAM.

## Arhitectura

```
Browser ─► frontend (React + TypeScript + MUI, nginx, :8080)
              └─ /api/* ─► backend (FastAPI, :8000)
                              ├─► PostgreSQL + pgvector (:5432)   documente, chunks, embeddings, conversații
                              ├─► Ollama (GPU, :11435)            qwen3.5:9b (răspunsuri) + bge-m3 (embeddings)
                              └─► reranker (GPU, :8090)           bge-reranker-v2-m3 în llama.cpp
```

Drumul unei întrebări în chat ([`backend/app/api/chat.py`](backend/app/api/chat.py)):

```
întrebare
  ├─ politețe („mulțumesc”)?                         → răspuns fix
  ├─ cod de model care nu e în fișe / altă marcă?    → refuz, fără LLM
  ├─ continuare („Și cât consumă?”)?                 → modelul luat din conversație
  ▼
căutare: bge-m3 (30 de candidați) + BM25 (30) → RRF ponderat → reranker pe primii 20 → 5 chunks
  ▼
prompt (reguli + cele 5 chunks numerotate) → qwen3.5:9b, temperatura 0, răspuns în flux (SSE)
  ▼
răspuns cu citări [n] → sursele, grupate pe fișă: secțiunea, pagina, link spre PDF
```

Panoul **Pașii** din chat arată fiecare etapă (analiza, regulile, căutarea, reranking-ul, promptul, generarea), cu timpii ei.
Un clic pe o citare [n] deschide chunk-ul citat, cu valorile din răspuns evidențiate în textul fișei. Refuzurile arată
altfel decât răspunsurile, iar un răspuns fix spune ce regulă s-a aplicat („Răspuns fix, fără LLM · formulă de politețe”).
Conversațiile se păstrează în browser (localStorage), cu o listă din care le redeschizi sau le ștergi.

**Paginile aplicației:** **Chat**; **Date** (documentele, calitatea extragerii, „Adaugă document” cu categoria propusă de
clasificator); **Clasificator** (comparația modelelor, confusion matrix, training-ul); **Evaluare** (căutarea, refuzul,
răspunsurile, cu exemple).

**API** (documentație interactivă la http://localhost:8000/docs): `POST /api/chat`, `GET /api/search`,
`GET /api/documents`, `GET /api/documents/stats`, `POST /api/documents/upload`, `POST /api/documents/url`, `POST /api/documents/suggest-category`,
`DELETE /api/documents/{id}`, `GET /api/files/{id}`, `GET /api/classifier`, `GET /api/evaluation`, `GET /api/health`,
`POST /api/messages/{id}/feedback`.

## Structura proiectului

```
backend/app/            API-ul (FastAPI) și logica aplicației
  ingestion/            extragere, curățare, paragrafe repetate, chunks, ingestie
  retrieval.py          căutarea: dense, BM25, RRF; reranker.py: reranking-ul
  rag.py                promptul, regulile, refuzurile, contextul conversației
  classifier.py         clasificatorul exportat (numpy)
  eda.py                analiza datelor pentru pagina Date (calculată din baza de date)
frontend/src/pages/     ChatPage, DataPage, ClassifierPage, EvalPage
db/init.sql             schema bazei de date
data/manifest.csv       lista documentelor, cu linkurile publice
data/evaluare/          seturile de întrebări (verificate de om) și lista de documente necunoscute
notebooks/              documentația pas cu pas (01–05); rulează codul aplicației
scripts/                descărcare, clasificator, evaluări, generatoarele seturilor de întrebări
reports/                rezultatele evaluărilor, citite de paginile Clasificator și Evaluare
models/                 clasificatorul exportat (+ pragul și embeddings de referință pentru documente necunoscute);
                        modelul de reranking (descărcat automat)
```

| notebook | conținut |
|---|---|
| [01 · Datele](notebooks/01_date_extragere_curatare.ipynb) | manifestul, extragerea din PDF, curățarea, paragrafele repetate, bilanțul corpusului |
| [02 · Chunk-urile](notebooks/02_chunks.ipynb) | împărțirea în chunks, comparația variantelor, mărimea |
| [03 · Căutarea](notebooks/03_evaluare_cautare.ipynb) | setul de întrebări, BM25 / dense / hibrid, remediile, rerankerul, refuzul fără LLM |
| [04 · Răspunsurile](notebooks/04_evaluare_raspunsuri.ipynb) | refuzul, răspunsurile, conversațiile, comunicarea, timpul, 4B vs 9B |
| [05 · Clasificatorul](notebooks/05_clasificator.ipynb) | EDA, preprocesarea, cele 5 modele, training-ul, evaluarea, alegerea finală |

## Cum rulez proiectul

Cerințe: Docker Desktop (cu WSL2 pe Windows) și o placă NVIDIA cu ~12 GB VRAM.

```bash
cp .env.example .env          # setări: parola bazei de date, modelele
docker compose up -d --build  # prima pornire descarcă imaginile și modelele (qwen3.5:9b, bge-m3, rerankerul): câțiva GB
```

- aplicația: http://localhost:8080
- API + documentație interactivă: http://localhost:8000/docs
- starea serviciilor: http://localhost:8000/api/health

**Documentele.** PDF-urile nu sunt în repository. Scriptul de mai jos le descarcă de la linkul din coloana `source_url`
a manifestului și le pune în `data/raw/`, la calea din coloana `uri` (doar biblioteca standard Python; fișierele care
există deja nu se ating). Apoi ingestia (extragere, chunks, embeddings):

```bash
python scripts/descarca_documente.py               # cele 202 PDF-uri, câteva minute
docker compose exec backend python -m app.ingestion
```

Un document nou se poate adăuga și din aplicație (**Date → Adaugă document**: PDF de pe calculator sau link) ori din linia
de comandă:

```bash
docker compose exec backend python -m app.ingestion.add_url URL --category camere   # link spre un PDF / o pagină
docker compose exec backend python -m app.ingestion.scan                           # PDF-uri puse în data/raw/pdfs/<categorie>/
```

**Notebook-urile și scripturile de evaluare** rulează pe Windows, din `venv`, cu serviciile din Docker pornite:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r notebooks/requirements.txt
jupyter lab notebooks/
```

Rezultatele din `reports/` se refac în ordinea: `python scripts/evaluare_cautare.py` → `python scripts/evaluare_raspunsuri.py`
→ `python scripts/clasificator.py` → `python scripts/documente_necunoscute.py` → `python scripts/rezumat_evaluare.py`. Răspunsurile LLM-ului se păstrează în
`data/cache/llm/` (inclus în proiect, alături de `data/cache/rerank/` și `data/cache/clasificator/`); fără acest cache, evaluarea răspunsurilor face câteva sute de apeluri la LLM (zeci de minute).

Dezvoltare frontend cu reîncărcare automată: `cd frontend && npm install && npm run dev` → http://localhost:5173

## Corespondența cu cerințele probei practice

| cerința | unde se găsește |
|---|---|
| 1. Problema și contextul de business | README §1; nb 05 §1 |
| 2. Dataset-ul: sursa (link), conținutul, coloanele | README §2; [`data/manifest.csv`](data/manifest.csv); nb 01 §1 |
| 3. EDA: `head()`, `info()`, `describe()`, missing values, grafice, observații | nb 05 §2 (7 grafice, fiecare cu „Ce observăm”); nb 01 §8; pagina Date (Analiza datelor); README §3 |
| 4. Preprocesarea: curățare, tokenization, train/test | nb 01, nb 02, nb 05 §3 și §3.1; README §4 |
| 5. Modelul: ce am ales și de ce | nb 05 §4 și §9; README §5 |
| 6. Training-ul și monitorizarea (grafic de loss) | nb 05 §4.1; pagina Clasificator; README §6 |
| 7. Evaluarea: confusion matrix, accuracy, P/R/F1, explicate | nb 05 §5; nb 03; nb 04 §2; pagina Evaluare; README §7 |
| Comparația: tabel și alegerea finală | nb 05 §9; nb 03 §5; nb 04; README §8 |
| Funcționalitatea: codul rulează și produce predicții | aplicația (chat și categoria propusă la „Adaugă document”); notebook-urile rulează fără erori |
| **Cerințe avansate** | |
| mai multe grafice (6-7+) | nb 05 §2 |
| mai multe modele testate | 4 modele + baseline (nb 05 §4) |
| analiza erorilor | nb 05 §5 și §7; nb 03 §4; nb 04 |
| hyperparameter tuning | `GridSearchCV` (nb 05 §4); `k1`, `b` și greutatea BM25 (nb 03 §5) |
| train / validation / test | nested cross-validation + întrebările în română ca test separat (nb 05 §3.1) |
| cross-validation | `GroupKFold`, 5 runde, pe familii de produse (nb 05 §3) |
| pipeline scikit-learn | [`scripts/clasificator.py`](scripts/clasificator.py) |
| notebook organizat | notebook-urile 01–05: secțiuni, observații, recapitulare |
| modelul salvat | [`models/clasificator_categorie.json`](models/clasificator_categorie.json) (ponderile în JSON, ca backend-ul să nu depindă de scikit-learn) |
| API | FastAPI (în loc de Flask): `POST /api/documents/suggest-category`, `POST /api/chat` |
| interfață și dashboard | aplicația web: Chat, Date, Clasificator, Evaluare |
