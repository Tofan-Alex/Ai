# Proiecte persistente CelLab

Acest contract înlocuiește ipotezele inițiale ale planului despre identificatori
derivați din nume și flush separat pentru fiecare pas.
Aplicația este destinată unei singure sesiuni locale. Nu există lock multi-sesiune.

Proiectele acceptă și `automaton_slug="custom"`; `automaton_name` este un câmp
opțional pentru eticheta din listă. Definiția completă a unui automat personalizat
se păstrează în `runs/<id>/metadata.json`, prin același format binar v2.
Aplicarea unor reguli noi publică o rulare nouă și ciorna compatibilă în metadatele
proiectului înainte de eliminarea istoricului vechi. Proiectele existente fără
`automaton_name` rămân compatibile.

## Model și directoare

```text
projects/
  .active_project                 # UUID-ul proiectului activ
  <project-uuid>/
    project.json                  # nume, tip, rulare activă, preferințe, ciornă
    runs/                         # un singur istoric curent
      <history-uuid>/
        metadata.json             # definiția completă a automatului, format v2
        run.json                  # cursor, viteză, cadre/s, sursă și datele rulării
        chunk_*.bin / chunk_*.idx  # loturi binare v2 confirmate
        pending.bin               # jurnalul incremental al lotului curent, dacă există
  .trash/                         # proiecte șterse din UI, recuperabile
  .creating_<uuid>/               # creare întreruptă; nu este listată ca proiect
```

UUID-urile de 32 de cifre hexazecimale sunt identități stabile. Redenumirea schimbă
doar eticheta din metadate; sunt permise proiecte cu același nume. Crearea se face
într-un director ascuns, apoi se publică prin redenumire după salvarea generației 0.
Ștergerea necesită confirmare în UI și mută proiectul în `.trash`; nu șterge
recursiv fișierele. Pentru recuperare manuală, cu aplicația oprită, mută directorul
din `.trash` înapoi în `projects/<id>`, folosind câmpul `id` din `project.json`.

## O singură simulare per proiect

Un proiect aparține unui tip de automat și păstrează doar simularea curentă.
Resetarea sau aplicarea unei configurații înlocuiește istoricul; nu există un
selector de rulări arhivate. Pentru a păstra alt experiment se creează alt proiect.
UUID-ul intern al istoricului permite publicarea sigură a înlocuirii: întâi se
salvează noua generație 0 și metadatele, apoi se elimină istoricile înlocuite,
numai din directorul proiectului validat. Dacă salvarea eșuează, istoricul anterior
rămâne activ. Dacă doar eliminarea eșuează, configurația nouă rămâne activă și UI
afișează o avertizare. O întrerupere înaintea eliminării poate lăsa date nefolosite;
următoarea resetare/aplicare le elimină. Același lucru se aplică arhivelor existente
din versiunea precedentă: nu sunt șterse la simpla deschidere a proiectului.
Resetarea copiază exact generația 0 a rulării active, inclusiv pentru exemplele
aleatoare; nu regenerează seed-ul și nu reutilizează viitorul rulării precedente.
Navigarea la un cursor anterior în aceeași rulare redă generațiile deja existente
înainte să calculeze altele noi.

## Confirmare și recuperare

`DurableHistory` păstrează formatul loturilor v2. Jurnalul incremental începe cu
identificatorul `CLBWAL03`. Fiecare înregistrare conține `CHUNK_HEADER` (generația
absolută, count=1, dimensiuni și bytes/celulă), o matrice binară și SHA-256 al
antetului și payload-ului. Primul record este publicat atomic prin fișier temporar,
flush, fsync și replace. Următoarele înregistrări se adaugă la sfârșit, cu flush și
fsync pentru fiecare generație, fără rescrierea prefixului. Bufferul are cel mult
32 de matrice. Pasul este confirmat înainte de actualizarea simulatorului și UI.

La o eroare de append se încearcă retragerea cozii prin truncate și fsync;
obiectul este marcat inutilizabil pentru alte scrieri și trebuie redeschis.
Închiderea sa nu poate confirma din greșeală bufferul cu pasul eșuat.

Când bufferul se umple, istoricul publică lotul v2, apoi indexul, și elimină
jurnalul. Dacă oprirea intervine între acestea, la reluare:

- loturile cu index confirmat sunt încărcate prin mecanismul existent;
- un `.bin` fără index nu este tratat ca lot confirmat;
- jurnalul valid recuperează matricele încă neincluse într-un lot;
- matricele din jurnal deja confirmate sunt verificate, fără duplicare;
- o coadă finală incompletă după cel puțin un record valid este ignorată;
- un record complet cu checksum invalid produce o eroare explicită;
- jurnalele atomice vechi (lot întreg + SHA-256) sunt în continuare acceptate.

Numărul de perechi de fișiere crește cu numărul de loturi, nu cu fiecare pas
automat. Pauza/navigarea pot confirma și loturi incomplete. Jurnalul scrie o
singură matrice nouă la fiecare generație, cu cost dependent de disc și dimensiunea
matricei. Nu se promite o latență sub 1 ms sau protecție absolută împotriva
defecțiunilor hardware. Operațiile de calcul întrerupte înaintea confirmării nu
sunt considerate generații salvate.

În rulare automată, `run.json` se salvează atomic o singură dată pe lot de calcul,
fără rescrierea configurației/ciornei din `project.json` pentru fiecare generație.
Comenzile explicite, pauza și oprirea la matrice goală salvează ambele fișiere,
în ordinea `run.json`, apoi `project.json`. Istoricul binar rămâne
sursa de adevăr pentru ultima generație. La deschidere, cursorul este limitat la
intervalul existent, viteza și frecvența afișării sunt validate, iar proiectul este
pus în pauză. Proiectele vechi fără `display_fps` folosesc implicit 10 cadre/s.
Definiția automatului vine din `metadata.json`, astfel încât modificarea regulilor
globale nu schimbă comportamentul unei rulări existente. Persistența mai multor
fișiere nu este o tranzacție unică; un cursor poate rămâne la ultima valoare
confirmată dacă procesul se oprește înaintea salvării metadatelor.

## Preferințe și erori

Ciorna editorului, pensula, sursa, dimensiunile, seed-ul și proporțiile sunt
asociate proiectului și salvate la schimbările primite de server. Configurația
se aplică simulării numai la apăsarea butonului explicit. Niciun server nu poate
salva un click pe care browserul nu l-a transmis înainte de închidere.

Metadatele necunoscute/corupte sunt raportate. Proiectele valide rămân listate;
directoarele ascunse de creare și recuperare nu sunt listate. Un proiect nou nu
este creat automat peste o colecție care conține numai proiecte invalide.
Proiectele vechi din `experiments/ui` nu sunt șterse sau convertite automat.

## Verificare

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -q
node tests/editor_interaction.mjs
```

Testele acoperă CRUD, identități stabile, reluare în pauză, istoric și cursor,
ciorne/preferințe după refresh, înlocuirea istoricului, definiția salvată, oprire forțată
într-un subprocess, jurnal nepublicat, jurnal rămas după confirmarea indexului,
metadate rămase în urmă și erori de integritate. CLI-ul folosește în continuare
istoricul standard, cu bufferul și contractul său existente.
