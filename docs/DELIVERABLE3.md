# Deliverable 3 — dataset de generații și experiment CNN

Actualizare: antrenarea salvează acum și un clasificator Categorical Naive Bayes
pe aceeași partiție train, fără acces la regulile de tranziție. Modelul folosește
cele nouă stări observate în fereastra `3×3`, cu Laplace smoothing (`alpha=1`).
Validation/test sunt folosite exclusiv pentru evaluare. Rezultatele Naive Bayes
apar în raportul `one_step` și `rollout`, în curbele de evaluare și în comparația
interactivă, cu istoric, hartă de erori, acuratețe și coloane CSV separate.
CNN-ul afișează și acuratețea validation după fiecare epocă și pentru epoca
selectată după minimum validation loss. Fișierele noi sunt `naive_bayes.npz`
(numărători) și `naive_bayes.json` (identitate dataset, definiție și validation).
Pentru proiecte personalizate în simulator, vezi [README](../README.md).

Obiectiv: rețeaua învață tranziția `generația t → generația t+1` din exemple
produse de simulatorul exact. Același flux suportă Game of Life, Brian's Brain
și Forest Fire, cu un model separat pentru fiecare automat. Antrenarea este
locală; nu există apeluri către agenți sau servicii AI. Generatorul și fluxul UI
acceptă și definiții noi, în formatul JSON al proiectului. Pentru antrenarea
CNN este necesară vecinătate Moore de rază 1; generatorul folosește toate
vecinătățile acceptate de simulator, independent de această limită.

## 1. Instalare pe Windows

Rulează comenzile din directorul proiectului, în PowerShell. Nu este necesară
activarea mediului virtual dacă folosești explicit executabilul de mai jos.
Mediul existent al proiectului poate fi reutilizat.

```powershell
# Numai dacă nu există deja .venv:
python -m venv .venv

# Varianta CPU, suficientă pentru primul experiment:
.\.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

Pentru GPU NVIDIA folosește comanda potrivită din
[selectorul oficial PyTorch](https://pytorch.org/get-started/locally/), apoi
instalează `requirements-ml.txt`. `--device cuda` selectează GPU-ul NVIDIA,
iar `--device cpu` selectează procesorul.

### macOS pe Apple Silicon

Din mediul virtual cu Python nativ ARM64, instalează dependențele și pornește aplicația.

```bash
python -m pip install -r requirements-ml.txt
python -m streamlit run streamlit_app.py
```

În **Experiment NN**, selectează **GPU Apple Silicon (MPS)** sau lasă opțiunea
implicită **Automat**. Comenzile `cellab_ml.train` și `cellab_ml.evaluate`
acceptă `--device mps`. Opțiunea `--device auto` încearcă, în ordine, CUDA,
MPS și CPU.

## 2. Generează datasetul

```powershell
.\.venv\Scripts\python.exe -m cellab_ml.generate --automaton game_of_life --runs 1000 --steps 30 --size 32 --seed 42 --output datasets/game_of_life
```

Se generează 1.000 de configurații inițiale distincte și cel mult 30 de tranziții
per simulare. Densitățile sunt variate. Brian's Brain include și celule `DYING`
la inițializare; Forest Fire include cel puțin o celulă `FIRE`.
La prima configurație repetată se păstrează tranziția care închide ciclul și
se oprește acea simulare. Nu se umple datasetul cu repetări ale aceleiași stări.

Împărțirea este pe **simulări întregi**, aproximativ 70% train, 15% validation,
15% test, nu pe generații sau celule amestecate. Partițiile pot conține tipare
locale comune sau pot converge la aceeași stare; identitatea unei simulări nu
traversează partițiile. Exemplele nu sunt observații statistice independente
la nivel de celulă.

```text
datasets/game_of_life/
  manifest.json
  train.npz
  validation.npz
  test.npz
```

Fiecare arhivă conține `x`, `y` (coduri numerice `[exemple, linii, coloane]`),
`run_ids`, `generations`, `initial`, `initial_run_ids`, `seeds` și `probabilities`.
`manifest.json` păstrează definiția completă a automatului, versiunea NumPy,
parametrii, împărțirea, distribuția claselor, proporția celulelor care se schimbă
și SHA-256 pentru fiecare arhivă. Reproducerea exactă presupune și aceleași
versiuni software. Generarea nu folosește proiectele personale salvate în UI.

### Automate noi

Generatorul folosește `Simulator` și nu implementează separat regulile de
tranziție. Pentru o definiție nouă folosește `--definition` în loc de
`--automaton`:

```powershell
.\.venv\Scripts\python.exe -m cellab_ml.generate --definition automata/automat_nou.json --runs 60 --steps 15 --size 16 --seed 42 --output datasets/automat_nou
```

Definiția este validată și salvată integral în manifest. Pentru automate noi,
distribuțiile inițiale sunt variate peste toate stările declarate, fără ipoteze
despre numele stărilor sau despre o stare inactivă. Aceeași definiție și același
seed reproduc datele, în același mediu software. Formatele numerice păstrează
și codurile stărilor care depășesc 255. Împărțirea pe simulări și oprirea la
prima repetare se păstrează. Sunt necesare cel puțin două stări și suficiente
matrici inițiale distincte pentru partițiile cerute; cazul cu o singură stare
este respins explicit fiindcă nu permite această separare.

Generatorul acceptă razele Moore și marginile suportate de motor. Modelul CNN
acceptă momentan numai raza 1. Comenzile de antrenare și evaluare folosesc
datasetul nou fără alte modificări; exemplele speciale ale automatelor incluse
nu sunt aplicate automatelor noi.

## 3. Antrenează rețeaua

```powershell
.\.venv\Scripts\python.exe -m cellab_ml.train --dataset datasets/game_of_life --output ml_runs/game_of_life --epochs 20 --batch-size 64 --learning-rate 0.001 --hidden 32 --seed 42 --device cpu
```

O epocă înseamnă o trecere prin toate exemplele train. Programul afișează eroarea
train, eroarea validation, acuratețea și macro-F1 pe validation.

Arhitectura: codificare one-hot a stărilor → convoluție `3×3`, 32 canale și ReLU
→ convoluție `1×1`, 32 canale și ReLU → convoluție `1×1`, câte un scor per stare.
Marginea se completează cu starea exterioară din definiție; pentru `wrap` se
folosește înfășurare circulară. Ieșirea are aceeași dimensiune ca intrarea.

Antrenarea folosește Adam și cross-entropy. Implicit, ponderile claselor sunt
`sqrt(max_count / class_count)`, limitate la 10, calculate doar pe țintele train.
Poți face un experiment de comparație cu `--class-weights none`.
Eroarea validation este întotdeauna cross-entropy **neponderată**. De aceea
valorile train ponderate și validation nu sunt direct comparabile ca nivel.

Se salvează modelul cu cea mai mică eroare validation. După 5 epoci consecutive
fără îmbunătățire se oprește anticipat; modifică pragul prin `--patience`.
Setul test nu este utilizat la antrenare sau alegerea epocii.

```text
ml_runs/game_of_life/
  best.pt                 # Ponderi și definiția automatului
  config.json             # Parametri, versiuni, identitatea datasetului
  history.json
  history.csv             # Evoluția metricilor pe epoci
  training_summary.json   # Eroare înainte/după și epoca aleasă
  training.png
```

Implicit se folosesc două fire CPU (`--threads 2`). Poți încerca alte valori și
poți compara duratele salvate. Durata depinde de procesor/GPU și de dataset.
Checkpointul este pentru inferență, nu pentru reluarea optimizatorului la mijlocul
antrenării. Pentru un nou experiment alege un director de ieșire nou.

## 4. Evaluează modelul pe test

```powershell
.\.venv\Scripts\python.exe -m cellab_ml.evaluate --dataset datasets/game_of_life --checkpoint ml_runs/game_of_life/best.pt --rollout-steps 1 5 10 20 --rollout-runs 100 --device cpu
```

Evaluarea cuprinde toate perechile din test pentru predicția unui pas și până
la 100 de configurații inițiale test pentru evoluția repetată. Fiecare pas al
rețelei primește propria predicție anterioară; referința exactă evoluează separat.
Pentru toate configurațiile inițiale test, mărește `--rollout-runs` la numărul lor.

Comparații:

- CNN antrenată;
- **persistence**: matricea rămâne neschimbată;
- **majority**: toate celulele primesc cea mai frecventă clasă din țintele train.

Metrici: acuratețe pe celule, precision/recall/F1 și suport pentru fiecare clasă,
macro-F1, proporția matricelor integral corecte și matrice de confuzie. Pentru
predicția unui pas se măsoară separat acuratețea pe celulele care chiar se schimbă;
valoarea este `null` dacă nu există astfel de celule. Macro-F1 exclude numai
clasele absente simultan din ținte și predicții.

Sunt verificate suplimentar exemplele incluse în proiect, iar la Game of Life
și block, blinker și glider. Aceste verificări nu aleg modelul. Matricea `16×16`
a tiparelor diferă de dimensiunea implicită de antrenare, ceea ce verifică și
folosirea modelului pe altă dimensiune.

```text
ml_runs/game_of_life/evaluation/
  report.json
  report.md
  confusion.png
  rollout.png
  example.png
```

Modelul și datasetul trebuie să corespundă exact: evaluarea verifică definiția
automatului și amprenta manifestului. Pentru repetarea evaluării folosește, de
exemplu, `--output ml_runs/game_of_life/evaluation_v2`.

**Interpretare:** 99% acuratețe pe celule nu implică o simulare corectă.
Celulele inactive pot domina, mai ales în Forest Fire. Verifică F1 pentru
`ALIVE`/`FIRING`/`FIRE`, matricile integral corecte și degradarea după 10–20 pași.
Nu presupune că modelul NN este mai rapid sau mai exact decât motorul NumPy;
scopul experimentului este învățarea tranziției și măsurarea limitelor ei.

## 5. Celelalte două automate

Rulează pe rând în PowerShell:

```powershell
foreach ($automatonSlug in @('brians_brain', 'forest_fire')) {
    .\.venv\Scripts\python.exe -m cellab_ml.generate --automaton $automatonSlug --runs 1000 --steps 30 --size 32 --seed 42 --output "datasets/$automatonSlug"
    if ($LASTEXITCODE -ne 0) { throw "Generarea datasetului a eșuat: $automatonSlug" }
    .\.venv\Scripts\python.exe -m cellab_ml.train --dataset "datasets/$automatonSlug" --output "ml_runs/$automatonSlug" --epochs 20 --device cpu
    if ($LASTEXITCODE -ne 0) { throw "Antrenarea a eșuat: $automatonSlug" }
    .\.venv\Scripts\python.exe -m cellab_ml.evaluate --dataset "datasets/$automatonSlug" --checkpoint "ml_runs/$automatonSlug/best.pt" --device cpu
    if ($LASTEXITCODE -ne 0) { throw "Evaluarea a eșuat: $automatonSlug" }
}
```

Păstrează arhitectura și parametrii identici pentru prima comparație între
automate. Ulterior poți compara ponderarea claselor, mai multe date sau mai multe
epoci, folosind validation pentru decizii. Nu regla repetat modelul după test.

## 6. Demonstrație în aplicație

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Selectează proiectul și apasă **Experiment NN** în ecranul simulatorului.
Se deschide pagina experimentului, iar simularea intră în pauză la generația
afișată. Butonul **Înapoi la simulator** revine la aceeași matrice și același
istoric; opțiunile și ciornele experimentului se păstrează la navigare.
În pagina experimentului alege automatul proiectului sau **Automat nou (JSON)**.
Definiția stabilește regulile folosite atât în antrenare, cât și în comparație.

În **Generează date și antrenează un model**, alege:

- numărul simulărilor inițiale distincte;
- numărul maxim de pași pentru fiecare simulare;
- latura matricelor de antrenare;
- epocile, dispozitivul și, opțional, un seed fix pentru reproducere.

Apasă **Generează, antrenează și evaluează**. Progresul arată generarea,
antrenarea și evaluarea independentă. Fiecare execuție primește directoare noi
în `datasets/` și `ml_runs/`, iar modelul rezultat este selectat automat.
Numărul efectiv al tranzițiilor este afișat după generare: `simulări × pași`
este o limită superioară, fiindcă simulările care intră într-un ciclu se opresc.
Interfața acceptă matrici de antrenare de până la `500×500`, 20.000 de simulări,
1.000 de pași per simulare și 2.000 de epoci. Combinația de simulări, pași și
latură este limitată la 256 de milioane de celule cumulate în tranzițiile
cerute (`simulări × pași × latură²`). Matricile mari folosesc loturi mai mici
la antrenare și evaluare. Antrenarea rulează local la apăsarea butonului;
așteaptă finalizarea înainte de comparație. Modelul salvat poate fi selectat
în sesiunile următoare fără repetarea antrenării.

În **Testează modelul pe o matrice**, alege **Matrice aleatoare** pentru un automat
inclus și setează numărul de linii și de coloane, densitatea și, pentru Forest Fire,
procentul de foc inițial. Apasă **Generează matricea de test**. Câmpul de seed poate
fi lăsat gol pentru a obține un seed nou la fiecare generare. Generatorul este
același ca în simulator. Pentru un automat personalizat poți introduce matricea
de test în JSON cu numele stărilor. Matricile de aici sunt folosite la comparație.

Alege un `best.pt` compatibil, numărul de pași N, apoi apasă **Compară predicția NN**.
Interfața acceptă până la 10.000 de pași pentru matrici de cel mult `128×128`.
Istoricul exact și istoricul NN sunt scrise pe disc în loturi binare de 32 de
generații. La navigare se citește cadrul cerut din fiecare istoric.
După selectarea modelului, pagina afișează **Acuratețe pe test**, procentul
matricelor integral corecte și macro-F1 din raportul salvat, chiar înainte de
comparație. Raportul trebuie să corespundă exact modelului selectat și datasetului
său; scorurile unui raport vechi nu sunt afișate ca rezultate ale modelului curent.
În lipsa raportului, pagina explică faptul că acuratețea pe test nu este disponibilă.
Sliderul **Pas afișat în comparație** navighează de la 0 la N. Pentru un pas
anume scrie numărul în **Mergi la pasul**. Rezultatul exact, predicția și harta
celulelor greșite apar alăturat. Tabelul, graficul și exportul CSV compară la
fiecare pas evoluția NN autonomă cu simulatorul. **Acuratețe NN la pasul afișat**
arată procentul celulelor corecte din cadrul selectat și se actualizează la
deplasarea sliderului. La pasul 0, matricea este comună, înainte de orice predicție.
Se măsoară separat predicția
unui singur pas pornind din starea exactă anterioară, pentru a diferenția eroarea
locală de acumularea erorilor. Modelele incompatibile sunt respinse.

Panoul răspunde separat pentru simulator, CNN și Naive Bayes la cele cinci
întrebări: starea după Y pași, stabilizare, apariția unei configurații, numărul
celulelor de tip X și cicluri. X și Y se aleg separat, independent de cursorul
vizual. Un lucrător în fundal continuă fiecare evoluție până la primul ciclu;
pașii vizuali nu trebuie calculați sau parcurși manual pentru a afla răspunsul.
După detectarea ciclului, inclusiv pașii foarte mari sunt rezolvați prin perioada
lui. Configurația căutată trebuie să aibă aceleași dimensiuni ca matricea de pornire;
pasul 0 este inclus. Un punct fix este un ciclu de perioadă 1. Cât timp nu există
un ciclu și evenimentul nu a apărut, se afișează calcul în curs. Calculul poate fi
oprit fără a declara fals că un eveniment este imposibil. Concluziile modelelor
sunt despre evoluțiile prezise, nu garanții pentru automatul real.

**Redă slideshow** parcurge sincron cele trei istorice la 1, 6 sau 24 pași/s
(Lentă / Medie / Foarte rapidă), cu pauză și oprire la ultimul cadru. Navigatorul
reține comenzile rapide prin numere de secvență și confirmări; răspunsurile
întârziate nu suprascriu pași ceruți mai recent. Navigarea și întrebările se
actualizează în fragmente separate, fără reconstruirea graficelor la fiecare pas.
Slideshow-ul este redat local în browser, cu `requestAnimationFrame` și loturi
de cadre preîncărcate. Nu există un timer Python care să rerandeze interfața la
fiecare cadru. Pachetele de cadre și cache-urile sunt limitate ca dimensiune;
matricele, hărțile de erori și acuratețile sunt sincronizate în aceeași componentă.
Canvas-urile păstrează grila de separatoare și sunt reutilizate între cadre.

Comparația are propriul director temporar, separat de istoricul proiectului.
Cadrele rămân disponibile în sesiunea curentă. Poți descărca matricele pasului
afișat, rezultatele tuturor pașilor în CSV și raportul JSON de test. Interfața
de simulare funcționează și fără dependențele ML.

## 7. Verificare și predare

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_ml -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Pentru un test rapid manual folosește `--runs 60 --steps 15 --size 16` la generare
și `--epochs 8` la antrenare, cu directoare separate, de exemplu
`datasets/demo_game_of_life` și `ml_runs/demo_game_of_life`. Acest test confirmă
funcționarea fluxului; rezultatele sale nu înlocuiesc experimentul complet.

Directoarele de ieșire trebuie să fie noi sau goale. Fișierele existente nu sunt
suprascrise. `datasets/` și `ml_runs/` sunt ignorate de Git: arhivează-le separat
pentru predare, împreună cu codul și raportul. Nu șterge datasetul folosit la
antrenare înainte de evaluare.

În prezentare include: întrebarea experimentului, generarea și împărțirea datelor,
distribuția claselor, arhitectura, parametrii, curbele de antrenare, comparațiile,
rezultatele pe clase și erorile acumulate în rollout. Păstrează/exportă separat
toate conversațiile cu asistenții, conform cerinței profesorului; raportul
experimental nu înlocuiește aceste conversații.

Rezultatele testelor mici executate în această implementare sunt descrise în
[Experiment demo](EXPERIMENT_DEMO.md).

Referințe de implementare:
[antrenare PyTorch](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html),
[salvarea și încărcarea ponderilor](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).
