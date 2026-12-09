# CelLab

Simulator generic de automate celulare — proiect AI, Deliverable 2 și 3.

## Automate personalizate în simulator

În **Proiect nou → Personalizat (JSON)** poți importa un fișier sau edita direct
definiția JSON: nume, stări, reguli, rază Moore și margini fixe/periodice.
Proiectul pornește dintr-o matrice aleatoare sau din editorul vizual, care folosește
toate stările declarate. Definiția este salvată împreună cu istoricul și se
restaurează la redeschidere, fără dependență de fișierele automatelor incluse.

În **Definiția automatului · import / editare / export** poți exporta definiția
oricărui proiect și modifica regulile unui proiect personalizat. Aplicarea
regulilor începe un istoric nou de la matricea afișată. Dacă au fost eliminate
stări prezente în matrice, noua matrice este umplută cu prima stare declarată.
Prima stare este folosită la ștergere în editor și ca fundal la generarea aleatoare;
celelalte stări împart egal densitatea aleasă. Nu este presupusă o stare inactivă:
automatele personalizate rulează până la pauză, inclusiv din matrice uniforme.
Simulatorul acceptă razele Moore validate de motor; comparația CNN/Naive Bayes
acceptă în prezent numai raza 1.

## Comparație CNN și Naive Bayes

Navigarea și redarea comparației au un navigator cu confirmări numerotate:
clickurile rapide păstrează ultimul pas cerut, chiar dacă un răspuns întârzie.
Slideshow-ul rulează local prin `requestAnimationFrame`, cu loturi de cadre
preîncărcate și memorie limitată. Python este apelat la comenzile utilizatorului
și la încărcarea lotului următor, nu pentru fiecare cadru. Curbele și exportul
CSV nu se reconstruiesc la fiecare cadru. Matricele și hărțile de erori folosesc
Canvas-uri persistente, cu separatoare între celule și rezoluție adaptată ecranului.
**Redă slideshow** pornește simultan cele trei istorice, cu
vitezele **Lentă** (1 pas/s), **Medie** (6 pași/s) și **Foarte rapidă** (24 pași/s).
La ultimul cadru se oprește; o nouă redare reîncepe de la 0. Navigarea manuală
pune slideshow-ul în pauză. Dacă randarea întârzie, nu sunt sărite generații.

Simulatorul are și preseturi suplimentare de redare (1, 8 și 50 pași/s), păstrând
cursoarele independente pentru viteză și cadre/s. Schimbarea vitezei și comenzile
din simulator actualizează numai panoul simulării, fără rerandarea întregii pagini.
Vitezele sunt ținte; performanța depinde de dimensiunea matricelor și de sistem.
Cursorul istoricului folosește confirmări de secvență; actualizările animației
nu suprascriu o selecție mai nouă primită din browser. Alegerea unui pas pune
simulatorul în pauză și păstrează generațiile deja calculate.

Cele cinci întrebări sunt analizate **independent de cursor și de numărul cadrelor
vizuale**. **Pasul X pentru matrice** stabilește separat matricea cerută și exportată,
fără a modifica slideshow-ul. Tipul celulelor și **Pasul Y pentru numărarea celulelor**
se aleg independent de X. Analiza rulează într-un fir de lucru, cu istoric temporar pe disc, până
la primul ciclu pentru fiecare metodă. La ciclu, analiza acelei metode se oprește
și rezolvă inclusiv pași Y foarte mari prin perioada ciclului. Sunt disponibile
matricea după Y pași, numărul celulelor X, stabilizarea, ciclul și prima apariție a
configurației căutate. Modificarea lui X/Y sau a țintei nu reantrenează modelele și
nu modifică istoria vizuală. Un eveniment absent este declarat imposibil numai
după verificarea ciclului. Până atunci răspunsul rămâne «Se calculează în fundal»;
pentru evoluții foarte lungi calculul poate fi oprit explicit.

Fiecare antrenare nouă salvează atât CNN-ul, cât și un clasificator **Categorical
Naive Bayes**, pe exact aceleași tranziții din partiția **train**. Naive Bayes
folosește cele nouă celule din fereastra `3×3`, inclusiv centrul, ca trăsături
categoriale independente condiționat de starea următoare. Învață frecvențele din
exemple, cu Laplace smoothing (`alpha=1`); nu citește regulile de tranziție și
nu folosește partițiile validation/test pentru antrenare.

Interfața afișează acuratețea validation a CNN-ului după fiecare epocă, acuratețea
validation a epocii selectate după loss și acuratețea validation Naive Bayes.
Comparația arată simulatorul exact, predicțiile ambelor modele, hărți de erori și
acurateți separate. Fiecare model își alimentează propria evoluție; separat este
măsurată predicția unui pas din starea exactă anterioară. Curbele, tabelul pe pași,
exportul CSV, întrebările despre evoluție și exportul matricelor JSON includ și
Naive Bayes. Pasul 0 este comun celor trei evoluții.

Modelele Naive Bayes sunt salvate fără pickle în `naive_bayes.npz` și
`naive_bayes.json`, lângă `best.pt`. La încărcare se verifică definiția, identitatea
datasetului și checksum-ul. Pentru un CNN mai vechi poți apăsa **Antrenează Naive
Bayes pe datasetul acestui CNN**, dacă datasetul original și `config.json` mai
sunt disponibile. Un CNN fără model Bayes rămâne utilizabil separat.

Metoda categorială urmează [formula standard Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html#categorical-naive-bayes);
implementarea folosește NumPy și nu adaugă dependențe.

## Deliverable 3: experiment cu rețele neuronale

Pachetul `cellab_ml` generează dataseturi de tranziții pentru cele trei automate,
antrenează câte o CNN locală și evaluează predicția unui pas și evoluția repetată.
Include separare train/validation/test pe simulări, metrici pe clase, comparații
simple, grafice și raport. În Streamlit, **Experiment NN** compară predicțiile
cu simulatorul exact. Dependențele ML sunt opționale, în `requirements-ml.txt`.

Comenzile complete pentru instalare, generare, antrenare, evaluare și predare:
**[Ghid Deliverable 3](docs/DELIVERABLE3.md)**.

Butonul **Experiment NN** din ecranul simulatorului deschide o pagină separată,
cu întoarcere prin **Înapoi la simulator**. Simularea intră în pauză, iar matricea,
istoricul și opțiunile experimentului se păstrează la navigare.
Pagina experimentului permite generarea datelor, antrenarea și evaluarea
direct din UI, pentru automatul proiectului sau pentru o definiție JSON nouă.
Poți alege numărul simulărilor inițiale, pașii per simulare, dimensiunea matricelor
și epocile. În lista **Dispozitiv de antrenare**, **Automat** folosește un GPU
compatibil când este disponibil și CPU în celelalte cazuri. Pe Mac cu Apple
Silicon poți selecta direct **GPU Apple Silicon (MPS)**.
Fiecare antrenare generează matricile inițiale cu un seed ales automat. Seed-ul
folosit se afișează în rezultat. Bifează **Folosește un seed fix** pentru a
reproduce datasetul cu aceleași setări.

În **Testează modelul pe o matrice**, selectează **Matrice aleatoare**, alege
dimensiunile, densitatea și un seed opțional și apasă **Generează matricea de test**.
Pentru automatele incluse, generatorul este același ca în simulator. Poți folosi
și matricea afișată în proiect sau o matrice JSON compatibilă cu automatul ales.
Selectează modelul salvat, scrie `4000` la **Pași preziși de rețea** și apasă
**Compară predicția NN**. Poți calcula până la 10.000 de pași pentru matrici de
cel mult `128×128`. Ambele istorice sunt stocate pe disc în loturi binare
temporare și sunt disponibile în sesiunea curentă.
Poți merge direct la orice pas calculat și vedea matricele, celulele greșite și
acuratețea. Graficul și exportul CSV acoperă toți pașii. CNN-ul acceptă în
prezent vecinătate Moore de rază 1.

## Interfață Streamlit

CelLab include o interfață în română pentru **Game of Life**, **Brian’s Brain** și
**Forest Fire**, cu matrice colorată, rulare automată, control pas cu pas și istoric.
Motorul folosește NumPy pentru calcul vectorizat. Dependențele motorului și ale
interfeței sunt declarate în `requirements.txt`.

Instalare pe Windows, din directorul proiectului:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run streamlit_app.py
```

Cu mediul virtual activat, comanda de pornire este:

```bash
python -m streamlit run streamlit_app.py
```

Aplicația redeschide ultimul proiect în pauză, cu istoricul, cursorul, viteza,
preferințele și ciorna editorului salvate. La prima pornire creează un proiect
Game of Life cu exemplul inclus centrat într-o matrice `20 × 20`.
În **Proiecte** poți crea mai multe experimente ale aceluiași automat, selecta
proiectul activ, redenumi sau șterge cu confirmare. Ștergerea mută directorul în
`projects/.trash/`, de unde poate fi recuperat manual. Identificatorul UUID al
proiectului rămâne stabil la redenumire.
În panoul lateral poți aplica exemplul original `5 × 5`, poți alege dimensiuni
noi, genera o configurație aleatoare cu seed sau construi o matrice în **Editor vizual**.
Alege starea de desenat și apasă pe celule; un al doilea click cu aceeași stare
golește celula. Poți folosi toate stările automatului, redimensiona matricea
(păstrând celulele care încap) sau apăsa **Golește matricea**. Matricele mari
se pot derula în editor. Ciorna se păstrează separat pentru fiecare proiect,
inclusiv când schimbi sursa. Modificarea controalelor de configurare
nu înlocuiește matricea până la apăsarea **Aplică configurația**. Configurațiile
invalide nu înlocuiesc experimentul curent. Sunt acceptate matrici de maximum
`500 × 500`. Încărcarea JSON a fost înlocuită de editorul vizual.

- **Pornește / Pauză** calculează generațiile la viteza cerută, între 0,5 și
  50 pași/s. **Afișare (cadre/s)** controlează separat actualizarea vizuală,
  între 1 și 30 cadre/s (implicit 10). Un cadru poate calcula mai multe generații;
  toate sunt păstrate în istoric. Lotul de calcul are un buget de aproximativ
  40 ms, verificat după fiecare pas, pentru ca comenzile să rămână accesibile.
  Viteza efectivă depinde de calcul, disc și browser; valorile controalelor sunt
  ținte, nu garanții. Întârzierile mari nu produc recuperări nelimitate în buclă.
- **Pas înainte** execută exact o tranziție în pauză; **Pas înapoi** afișează
  generația anterioară. În timpul animației, butoanele de pas sunt dezactivate.
- **Istoric** navighează numai între generațiile calculate și pune animația
  în pauză. Din trecut, pasul înainte sau rularea automată redau întâi istoricul
  existent, apoi continuă simularea, fără a suprascrie trecutul.
- **Resetare** revine la exact aceeași matrice inițială, inclusiv pentru
  configurațiile aleatoare, și șterge istoricul calculat. **Aplică configurația**
  înlocuiește matricea inițială și istoricul. Fiecare proiect păstrează o singură
  simulare curentă; pentru un experiment separat creează alt proiect.
- Rularea nu are limită numerică de generații. Se încheie când toate celulele
  sunt `DEAD` (Game of Life), `OFF` (Brian’s Brain) sau `EMPTY` (Forest Fire),
  atât pentru exemplele incluse, cât și pentru configurațiile aleatoare sau desenate.
  Ultima matrice goală se afișează și se salvează, iar istoricul rămâne navigabil.
  La Brian’s Brain, celulele `DYING` sunt urmărite până devin și ele `OFF`.
  Configurațiile stabile și oscilatorii care nu sunt goale continuă până apeși
  **Pauză**; exemplul Game of Life inclus este un astfel de oscilator.
  În Forest Fire, copacii neatinși de foc fac matricea în continuare nevidă.

Proiectele au rulări independente. La schimbarea proiectului, rularea anterioară
intră în pauză; la revenire se păstrează matricea, cursorul și viteza.
Statisticile corespund configurației afișate, inclusiv în trecut. Ciclurile sunt
semnalate fără oprirea automată a oscilațiilor. Forest Fire folosește regulile
deterministe existente, fără regenerare sau aprindere spontană; seed-ul afectează
doar generarea configurației inițiale.

Istoricele UI se salvează în:

```text
projects/<proiect-uuid>/runs/<rulare-uuid>/
```

UI-ul utilizează `DurableHistory`, compatibil cu loturile binare v2 și cu buffer
de 32 de matrice. Fiecare generație nouă este confirmată pe disc înainte de a fi
afișată, printr-un jurnal incremental `pending.bin`, reutilizat pentru lotul curent.
Astfel nu se creează câte o pereche de fișiere pentru fiecare generație.
La reluare, jurnalul este verificat și integrat în istoricul binar; metadatele
cursorului sunt reconciliate cu generațiile existente. Definiția automatului
se încarcă din istoricul salvat. Proiectele sunt proiectate pentru o singură
sesiune locală, fără blocare între utilizatori. Detalii: [contractul persistenței](docs/PERSISTENCE.md).
Istoricele vechi din `experiments/ui/` rămân pe disc; nu sunt importate automat.

Fișierele interfeței sunt `streamlit_app.py`, `cellab_ui/controller.py`,
`cellab_ui/presentation.py`, `cellab_ui/editor.py`, `cellab_ui/editor.js`,
`cellab_ui/style.css` și `.streamlit/config.toml`.
Matricea și editorul sunt randate prin Canvas, cu celule pătrate inclusiv pentru
matrici dreptunghiulare. Către browser se trimit codurile numerice compacte și
paleta, fără SVG pe fiecare cadru. Editorul folosește o componentă Streamlit
bidirecțională (necesită Streamlit 1.66+), acceptă desenare prin tragere și
tastatura (săgeți, Spațiu/Enter) și transmite doar celulele modificate într-o tușă.
Confirmările numerotate păstrează editările noi când un răspuns întârzie.
Celelalte controale sunt native Streamlit; animația folosește un fragment
temporizat, fără bucle blocante. Mecanismul urmează documentația oficială
[Streamlit fragments](https://docs.streamlit.io/develop/concepts/architecture/fragments).

Verificare (cu dependențele instalate pentru testele UI):

```bash
python -m unittest discover -s tests -v
```

Testele de control verifică temporizarea, echivalența cu motorul, istoricul,
resetarea, izolarea automatelor și oprirea la matrice goală. Testele `AppTest` verifică integrarea
widgeturilor; sunt omise automat dacă Streamlit nu este instalat.
Testele editorului includ mesajele clientului către Streamlit, aplicarea explicită,
toate stările și păstrarea ciornei la redimensionare/schimbarea sursei.
Handler-ele JavaScript pot fi verificate separat cu `node tests/editor_interaction.mjs`.

## Structura proiectului

```text
Ai/
├── cellab/
│   ├── __init__.py             # Exporturile publice
│   ├── models.py               # Structuri de date imutabile
│   ├── binary.py               # BinaryState și codificarea numerică a celulelor
│   ├── validation.py           # Validarea definițiilor JSON
│   ├── loader.py               # Citire JSON și conversie modele ↔ JSON
│   ├── simulator.py            # Evoluția generațiilor direct pe coduri numerice
│   ├── history.py              # Buffer binar, loturi .bin și indexuri .idx
│   └── migration.py            # Conversie explicită a istoricelor vechi JSONL
├── automata/
│   ├── game_of_life.json
│   ├── brians_brain.json
│   └── forest_fire.json
├── examples/
│   ├── game_of_life_state.json
│   ├── brians_brain_state.json
│   └── forest_fire_state.json
├── tests/
│   ├── __init__.py
│   ├── test_binary.py
│   ├── test_demo.py
│   ├── test_history.py
│   ├── test_loader.py
│   ├── test_migration.py
│   ├── test_simulator.py
│   └── test_validation.py
├── demo.py                    # Demonstrație în terminal
├── main.py                    # Fișier existent, păstrat pentru integrare
└── README.md
```

Proiectul necesită Python 3.10+ și NumPy; interfața necesită și Streamlit.
Sunt implementate modelele de date, configurațiile, validarea și încărcarea
definițiilor JSON, precum și motorul generic de simulare.
Istoricul opțional salvează matricele în loturi, detectează cicluri și permite
recuperarea generațiilor, continuarea experimentelor și slideshow în terminal.

## Contractul definițiilor JSON — versiunea 1

Toate cele trei automate folosesc același format:

| Câmp | Semnificație |
| --- | --- |
| `schema_version` | Versiunea formatului, momentan `1`. |
| `name` | Numele automatului. |
| `states` | Lista ordonată a stărilor, fără duplicate. `keep` este rezervat. |
| `neighborhood` | Tipul vecinătății (`moore`) și raza pozitivă întreagă. |
| `boundary` | Tipul marginilor: `fixed` sau `wrap`. |
| `rules` | Lista ordonată a regulilor de tranziție. |
| `default` | Starea rezultată dacă nicio regulă nu se aplică sau `keep`. |

Vecinătatea Moore include toate pozițiile din pătratul de rază `radius`,
cu excepția poziției centrale. Numărul pozițiilor vecine este
`(2 * radius + 1) ** 2 - 1`; pentru raza 1 sunt 8 vecini.
La margini `fixed`, pozițiile din afara matricei au starea `outside_state`,
care trebuie declarată în `states`. La margini `wrap`, coordonatele se
înfășoară pe dimensiunile matricei, iar `outside_state` se omite.
Fiecare deplasare din vecinătate este numărată separat. Pe matrici foarte
mici cu `wrap`, mai multe deplasări pot ajunge la aceeași celulă și sunt
numărate de mai multe ori; se exclude numai deplasarea centrală `(0, 0)`.

O regulă conține `when.state` (starea curentă), opțional `when.neighbors`
și `then` (starea următoare). Condiția de vecinătate numără numai vecinii
aflați în `neighbors.state` și acceptă una dintre următoarele variante:

- `count`: număr exact de vecini;
- `count_in`: listă nevidă de numere acceptate;
- `min` și/sau `max`: limite inclusive; o limită omisă este 0, respectiv
  numărul maxim de vecini.

`count`, `count_in` și varianta cu limite nu se combină în aceeași condiție.
Valorile sunt întregi între 0 și numărul maxim de vecini, iar `min <= max`.
Dacă lipsește `when.neighbors`, regula depinde doar de starea curentă.
Stările din condiții și din `then` trebuie să existe în `states`.
Aceste cerințe sunt verificate automat la încărcare. Câmpurile necunoscute
sunt respinse, inclusiv în obiectele imbricate, pentru a detecta greșelile
de scriere. Toate câmpurile din tabel sunt obligatorii; în `neighborhood`
sunt obligatorii atât `type`, cât și `radius`. Lista `rules` poate fi goală,
caz în care se folosește exclusiv `default`.

Regulile se evaluează în ordinea din fișier și se aplică **prima regulă
potrivită**. Dacă nicio regulă nu se aplică, se folosește `default`.
Valoarea `keep` înseamnă păstrarea stării curente.
Toate celulele unei generații trebuie evaluate pe baza aceleiași matrice
vechi, iar rezultatele scrise într-o matrice nouă.

## Legătura dintre JSON și modelele Python

| JSON | Model Python |
| --- | --- |
| Definiția completă | `AutomatonDefinition` |
| `neighborhood` | `Neighborhood` |
| `boundary` | `Boundary` |
| Un element din `rules` | `Rule` |
| `when.state` | `Rule.current_state` |
| `then` | `Rule.next_state` |
| `when.neighbors` | `Rule.neighbors`, de tip `NeighborCondition`, sau `None` |

Listele `states`, `rules` și `count_in` devin tuple la încărcare.
Modelele sunt `dataclass(frozen=True)` și folosesc valori imutabile;
condițiile au câmpuri explicite, fără dicționare mutabile în model.
Adnotările de tip și `frozen=True` nu înlocuiesc validarea datelor.

Exemplu de construire manuală a unei reguli:

```python
from cellab import NeighborCondition, Rule

survival = Rule(
    current_state="ALIVE",
    next_state="ALIVE",
    neighbors=NeighborCondition(state="ALIVE", count_in=(2, 3)),
)
```

## Automatele incluse

| Automat | Tranziții | Implicit |
| --- | --- | --- |
| Game of Life | `ALIVE` supraviețuiește cu 2 sau 3 vecini `ALIVE`; `DEAD` devine `ALIVE` cu exact 3. | `DEAD` |
| Brian's Brain | `FIRING → DYING`, `DYING → OFF`; `OFF → FIRING` cu exact 2 vecini `FIRING`. | `OFF` |
| Forest Fire | `FIRE → EMPTY`; `TREE → FIRE` cu cel puțin un vecin `FIRE`. | `keep` |

Configurațiile folosesc vecinătate Moore de rază 1 și margini fixe cu
starea inactivă a fiecărui automat. Forest Fire este varianta deterministă
de propagare a focului, fără regenerare de copaci sau aprindere spontană.

## Încărcarea unui automat

Din directorul proiectului, într-un script Python sau într-o sesiune Python:

```python
from cellab import load_automaton

automaton = load_automaton("automata/game_of_life.json")

print(automaton.name)                    # Game of Life
print(automaton.states)                  # ('DEAD', 'ALIVE')
print(automaton.rules[0].neighbors)       # NeighborCondition cu count_in=(2, 3)
```

`load_automaton` acceptă un `str` sau un `pathlib.Path`. Căile relative sunt
raportate la directorul curent al procesului. Funcția citește fișierul UTF-8,
validează datele și întoarce un `AutomatonDefinition` complet.
Ordinea stărilor și a regulilor din JSON este păstrată.

Pentru verificarea unui dicționar deja citit din JSON, se poate apela
`validate_definition(data)`. Funcția întoarce `None` pentru date valide și
nu modifică dicționarul primit.

JSON-ul invalid, codificarea incorectă și definițiile invalide produc
`InvalidAutomatonDefinition`, o subclasă a lui `ValueError`. Loader-ul include
calea fișierului în mesaj; pentru sintaxă JSON invalidă indică linia și coloana,
iar pentru o definiție invalidă indică câmpul problematic. De exemplu:

```text
automata/game_of_life.json: rules[0].then: stare necunoscută 'LIVE'. Stări permise: DEAD, ALIVE.
```

Erorile de acces la fișier rămân excepții native Python: `FileNotFoundError`,
`PermissionError` etc. Exemplu de tratare:

```python
from cellab import InvalidAutomatonDefinition, load_automaton

try:
    automaton = load_automaton("automata/game_of_life.json")
except InvalidAutomatonDefinition as error:
    print(f"Definiție invalidă: {error}")
except OSError as error:
    print(f"Fișierul nu poate fi citit: {error}")
```

## Crearea și rularea unei simulări

`AutomatonDefinition.states` descrie stările posibile ale unei celule.
Matricea simulării descrie starea fiecărei celule la o anumită generație.
La intrare și pentru afișare, matricele pot fi liste Python cu numele stărilor;
fiecare linie trebuie să aibă aceeași lungime și matricea trebuie să fie nevidă.
La inițializare, simulatorul le codifică într-o `BinaryState` imutabilă.
Toate generațiile intermediare sunt calculate și păstrate binar.

```python
from cellab import Simulator, load_automaton

definition = load_automaton("automata/game_of_life.json")
initial_state = [
    ["DEAD", "DEAD", "DEAD"],
    ["ALIVE", "ALIVE", "ALIVE"],
    ["DEAD", "DEAD", "DEAD"],
]

simulator = Simulator(definition, initial_state)
print(simulator.generation)       # 0

next_state = simulator.step()
print(simulator.generation)       # 1
print(next_state)
# [['DEAD', 'ALIVE', 'DEAD'],
#  ['DEAD', 'ALIVE', 'DEAD'],
#  ['DEAD', 'ALIVE', 'DEAD']]

simulator.run(9)                  # Încă 9 generații, până la generația 10
print(simulator.current_state)
```

Definiția trebuie să fie validă; `load_automaton` asigură această verificare.
`Simulator` verifică matricea și pornește de la generația 0. O matrice goală,
linii de lungimi diferite sau stări necunoscute produc `InvalidWorldState`,
o subclasă a lui `ValueError`, cu poziția celulei problematice când este cazul.

`step()` avansează cu o generație, iar `run(n)` avansează cu încă `n`
generații. `n` trebuie să fie un întreg nenegativ; `run(0)` păstrează generația.
`step()` și `current_state` oferă matrice text pentru afișare; `run(n)`
decodează numai rezultatul final. Variantele `step_binary()`, `run_binary(n)`
și proprietatea `current_binary_state` păstrează datele binare inclusiv la
ieșire. Payload-urile sunt bytes imutabili, iar matricele text sunt copii.

Pentru calcularea unei singure generații fără un obiect `Simulator`:

```python
from cellab import step

next_state = step(initial_state, definition)
```

Funcția păstrează matricea primită și construiește una nouă. Fiecare celulă
citește generația veche, numără codurile numerice ale vecinilor și aplică prima regulă
potrivită sau `default`. Motorul suportă toate condițiile din contractul JSON,
raze Moore pozitive și ambele tipuri de margini, fără ramificații după numele
automatului.

## Demonstrație în terminal

Din directorul proiectului, rulează Game of Life cu matricea blinker inclusă:

```bash
python3 demo.py --steps 4
```

Programul afișează matricea inițială (generația 0) și fiecare generație nouă.
Cele trei celule orizontale devin verticale și revin la forma inițială după
doi pași. Pentru Brian's Brain și Forest Fire:

```bash
python3 demo.py --automaton automata/brians_brain.json \
  --state examples/brians_brain_state.json --steps 3

python3 demo.py --automaton automata/forest_fire.json \
  --state examples/forest_fire_state.json --steps 2
```

`--automaton` și `--state` acceptă și alte fișiere conforme cu formatul
proiectului. `--state` conține doar matricea JSON, ca în `examples/`.
Când alegi alt automat, specifică și matricea cu stările corespunzătoare.
`--steps 0` afișează numai generația inițială.

## Rularea testelor

Din directorul proiectului:

```bash
python3 -m unittest discover -s tests -v
```

Testele verifică încărcarea celor trei automate, conversia în modele
imutabile, ordinea regulilor, marginile fixe și periodice, condițiile de
vecinătate, definițiile invalide și erorile de citire. Motorul necesită NumPy.

Testele motorului compară generații concrete pentru cele trei automate și
verifică blinker-ul, un bloc stabil și deplasarea unui glider. Sunt testate
și marginile, raza vecinătății, prioritatea regulilor, protejarea matricelor
și continuarea unei simulări existente.

Testele istoricului verifică limita bufferului, accesul la orice generație,
hash-urile stabile, coliziunile simulate, scrierile eșuate, loturile incomplete,
fișierele corupte, slideshow-ul și reluarea celor trei automate fără diferențe
față de o rulare neîntreruptă.

## Persistence: hash-uri și loturi de matrice

Istoricul se activează printr-un `SimulationHistory` asociat simulatorului.
Fiecare experiment are propriul director nou, care nu este suprascris dacă
există deja. Definiția automatului este inclusă în istoric, deci reluarea nu
depinde de fișierul JSON original. Definiția automatului rămâne JSON;
loturile, indexurile și stările intermediare folosesc format binar v2.

Codul unei stări este poziția ei în `definition.states`. Pentru Game of Life,
`DEAD = 0` și `ALIVE = 1`; pentru Forest Fire, `EMPTY = 0`, `TREE = 1`, `FIRE = 2`.
Celulele sunt scrise în ordinea liniilor, fără nume de stări, delimitatori
JSON sau separatori între generații. Dimensiunile se păstrează în antetul lotului.

| Număr de stări posibile | Bytes/celulă | Codificare |
| --- | --- | --- |
| Până la 256 | 1 | unsigned 8-bit |
| Până la 65.536 | 2 | unsigned 16-bit, little-endian |
| Până la 2³² | 4 | unsigned 32-bit, little-endian |

Cele trei automate incluse folosesc **un byte/celulă**: o matrice `5 × 5`
are 25 bytes de payload, iar una `1000 × 1000` are 1.000.000 bytes.
Antetul și hash-urile sunt suplimentare. Datele nu sunt comprimate.

În memorie se păstrează un hash SHA-256 pentru fiecare generație, inclusiv
generația 0, și indexul pozițiilor de pe disc. Doar bufferul păstrează matrice
istorice complete sub formă de `BinaryState`, cel mult `buffer_size = n`.
Înainte să intre matricea n+1, cele n payload-uri sunt scrise direct într-un
lot `.bin`, iar bufferul este golit. Hash-urile au câte 32 bytes în memorie
și pe disc; `history.hashes` le oferă în formă hexazecimală pentru afișare.
Hash-ul include dimensiunile, numărul de bytes/celulă și payload-ul matricei.

Exemplu pentru `n = 3`, după calcularea generației 7:

```text
RAM:    hash[0] ... hash[7] + index
        buffer: generațiile 6, 7
Disc:   lotul 0: generațiile 0, 1, 2
        lotul 3: generațiile 3, 4, 5
```

La `flush()` sau `close()` se scrie și ultimul lot incomplet. `with` apelează
automat `close()` la ieșire, inclusiv dacă apare o excepție în bloc.
Simulatorul păstrează starea curentă binară și o poate partaja cu istoricul,
deoarece este imutabilă. Afișarea poate crea o matrice text temporară. Limita `n` se referă
la bufferul istoricului, nu la toate copiile deținute de codul apelant.
Memoria pentru hash-uri și index crește cu numărul generațiilor; matricele
istorice nu se acumulează toate în RAM.

Un director salvat conține:

```text
experiments/rulare_binara/
├── metadata.json                  # Format, buffer_size și definiția automatului
├── chunk_000000000000.bin          # Antet + payload-urile generațiilor 0, 1, 2
├── chunk_000000000000.idx          # Antet + câte un hash de 32 bytes/generație
├── chunk_000000000003.bin
└── chunk_000000000003.idx
```

Antetul `.bin` are 41 bytes, cu formatul little-endian `<8sQQQQB`: identificatorul
`CLBCHN02`, prima generație, numărul stărilor din lot, numărul de linii,
numărul de coloane și bytes/celulă. Antetul `.idx` are 24 bytes (`<8sQQ`):
identificatorul `CLBIDX02`, prima generație și numărul intrărilor.

Poziția unei stări în lot se calculează direct:

```text
offset = 41 + poziție_în_lot × linii × coloane × bytes_pe_celulă
```

Citirea folosește `seek()` și citește numai payload-ul generației cerute,
fără parsare JSON, încărcarea întregului lot sau recalcularea pașilor anteriori.
La citire se verifică hash-ul, dimensiunile și codurile stărilor. Indexul fiecărui
lot este publicat atomic după scrierea datelor; un fișier de date rămas fără
index după o scriere întreruptă nu este tratat ca lot confirmat.

O oprire forțată a procesului poate pierde ultimul buffer încă nesalvat.
`flush()` creează un punct de salvare explicit. Implementarea permite un
singur scriitor pe experiment; nu se folosesc două simulatoare simultan
pentru același director.

### Folosire în Python

```python
from cellab import SimulationHistory, Simulator, load_automaton

definition = load_automaton("automata/game_of_life.json")
initial = [
    ["DEAD", "DEAD", "DEAD"],
    ["ALIVE", "ALIVE", "ALIVE"],
    ["DEAD", "DEAD", "DEAD"],
]

with SimulationHistory("experiments/rulare_binara", definition, buffer_size=3) as history:
    simulator = Simulator(definition, initial, history=history)
    simulator.run_binary(10)         # Fără matrice text intermediare

    grid_at_4 = history.get_state(4)  # Din buffer sau de pe disc, după caz
    binary_at_4 = history.get_binary_state(4)
    print(binary_at_4.data)          # bytes, 9 bytes pentru exemplul 3 × 3
    print(history.hashes[4])         # Hash-ul generației 4
    print(history.cycle)             # CycleInfo(start_generation=0, repeated_generation=2)
    print(history.cycle.period)      # 2 pentru blinker
    history.flush()                 # Salvează toate generațiile calculate până acum

# Redeschidere și continuare de la ultima stare, fără a dubla generația 10:
with SimulationHistory.open("experiments/rulare_binara") as history:
    simulator = Simulator.from_history(history)
    simulator.run_binary(5)          # Ajunge la generația 15, numai pe bytes

# Slideshow: consumă câte o matrice; nu construiește o listă cu tot istoricul.
with SimulationHistory.open("experiments/rulare_binara") as history:
    for generation, grid in enumerate(history.iter_states()):
        print(generation, grid)      # Aici se poate conecta ulterior interfața grafică
```

`get_state(i)` oferă matricea text pentru afișare; `get_binary_state(i)` oferă
direct un `BinaryState` cu payload imutabil. `iter_states(start, stop)` și
`iter_binary_states(start, stop)` parcurg intervalul `[start, stop)` în forma
aleasă. Fără limite, parcurg toate stările disponibile, câte una.
Citirea nu schimbă generația curentă a simulatorului.

Pentru a continua independent de la orice generație salvată:

```python
with SimulationHistory.open("experiments/rulare_binara") as history:
    snapshot = history.get_binary_state(4)
    branch = Simulator.from_snapshot(history.automaton, snapshot, generation=4)
    branch.run_binary(3)             # Ajunge la generația 7
```

Această ramură rulează separat, fără istoric atașat, și nu modifică generațiile
originale. Pentru a salva un experiment nou pornind de la snapshot, creează
un `SimulationHistory` nou și un `Simulator(definition, snapshot, history=nou)`;
în acel experiment snapshot-ul este generația 0.

Un hash repetat declanșează compararea matricelor. Numai dacă sunt egale este
raportat un ciclu. `cycle` reține prima repetiție confirmată și perioada ei;
o stare stabilă are perioada 1. Detectarea ciclului nu oprește automat rularea.

### Salvare, continuare și slideshow în terminal

Din directorul `Ai`, creează un experiment cu cel mult 3 matrice în buffer:

```bash
python3 demo.py --history experiments/rulare_binara --buffer-size 3 --steps 10
```

Continuă de la generația 10 până la 15, folosind definiția și bufferul salvate:

```bash
python3 demo.py --resume experiments/rulare_binara --steps 5
```

Afișează toate generațiile, cu o pauză de o jumătate de secundă între cadre:

```bash
python3 demo.py --replay experiments/rulare_binara --delay 0.5
```

Într-un terminal interactiv, cadrul nou îl înlocuiește pe cel vechi. Dacă
ieșirea este redirecționată, cadrele sunt tipărite în ordine, fără ștergerea
ecranului. `--delay 0` le parcurge fără pauză. Replay-ul citește istoricul și
nu recalculează generațiile. La `--resume` și `--replay` nu este nevoie să
transmiți fișierele originale prin `--automaton` și `--state`.
Pentru o singură generație, de exemplu 4:

```bash
python3 demo.py --replay experiments/rulare_binara --generation 4
```

Pentru o simulare nouă, folosește un alt nume dacă directorul există deja.

### Conversia experimentelor JSONL existente

Istoricele v1 nu sunt modificate sau suprascrise automat. Conversia copiază
toate generațiile, în ordine, într-un director nou, cu verificarea hash-urilor
vechi și calcularea hash-urilor pentru reprezentarea binară:

```bash
python3 demo.py --convert-jsonl experiments/test_istoric \
  --output experiments/test_istoric_binar --buffer-size 3
```

După conversie, `--resume`, `--replay` și accesul la orice generație se folosesc
pe directorul nou. Fișierele JSONL originale rămân intacte. Conversia se face
o singură dată; rularea și salvarea ulterioară folosesc exclusiv stări binare.

## Performanță

Motorul citește payload-ul binar prin `numpy.frombuffer`, numără vecinii prin
sume de dreptunghiuri și aplică regulile prin măști booleene. Regulile sunt
grupate după starea sursă, condițiile mici sunt precalculate, iar bufferele de
lucru sunt reutilizate. Ieșirile rămân bytes imutabili, independenți de buffere.
Sunt numărate doar stările cerute de regulile accesibile.

Pentru măsurători reproductibile, din rădăcina proiectului:

```powershell
.\.venv\Scripts\python -m benchmarks.performance
# Opțional: comparație cu o revizie Git care conține motorul anterior.
.\.venv\Scripts\python -m benchmarks.performance --compare-revision REVIZIE
```

Pe sistemul de dezvoltare, pentru Game of Life la `100 × 100`, motorul anterior
a necesitat aproximativ 28,6 ms/generație, iar cel vectorizat 0,18 ms/generație
(circa 160×). Payload-ul vizual a scăzut de la aproximativ 183 KiB la 13 KiB.
Cu istoricul durabil și fsync pentru fiecare generație, calculul și salvarea au
necesitat aproximativ 1,7 ms/generație. Aceste măsurători nu includ randarea în
browser și depind de sistem; scriptul compară și rezultatele celor două motoare.
