# Rezultatele experimentelor de verificare

Aceste experimente mici au fost executate pentru verificarea implementării.
Pentru deliverable, folosiți și fluxul complet din [ghid](DELIVERABLE3.md).

Configurație comună: 60 de simulări inițiale distincte per automat, matrici
`16×16`, până la 15 tranziții per simulare, seed 42. Împărțire: 42 simulări train,
9 validation, 9 test. Prima configurație repetată încheie generarea acelei
simulări. CNN cu 32 de canale, Adam, learning rate 0,001, batch size 32,
ponderare a claselor activată, 8 epoci, seed 42, CPU cu două fire.
În toate cele trei cazuri, validation a ales epoca 8.

Mediul verificat: Python 3.13.12, NumPy 2.5.4, PyTorch 2.15.0+cpu.

| Automat | Perechi train / validation / test | Acuratețe CNN, un pas | Macro-F1 CNN | Matrice integral corecte |
| --- | --- | ---: | ---: | ---: |
| Game of Life | 520 / 115 / 92 | 95,92% | 0,9246 | 17,39% |
| Brian's Brain | 539 / 123 / 104 | 96,91% | 0,9157 | 30,77% |
| Forest Fire | 328 / 80 / 67 | 96,12% | 0,7969 | 26,87% |

| Automat | Acuratețe persistence | Acuratețe majority | Acuratețe CNN după 20 de pași |
| --- | ---: | ---: | ---: |
| Game of Life | 85,91% | 85,91% | 60,29% |
| Brian's Brain | 79,51% | 87,56% | 46,01% |
| Forest Fire | 86,35% | 84,72% | 65,80% |

Primele două coloane sunt evaluate pe toate perechile test. Ultima coloană
folosește cele 9 configurații inițiale test și predicții repetate ale rețelei;
nu reprezintă aceeași distribuție de intrare ca evaluarea tuturor perechilor.
Rezultatele arată că antrenarea funcționează, dar că erorile locale se acumulează.
Rețelele demo nu reproduc exact simulatorul. Un experiment complet trebuie să
urmărească și corectitudinea matricelor întregi și performanța pe fiecare clasă.

Artefactele locale sunt în `datasets/demo_<automat>/` și
`ml_runs/demo_<automat>/`: ponderi, configurație, curbe, raport JSON/Markdown și
grafice de evaluare. Aceste directoare sunt ignorate de Git și trebuie arhivate
separat pentru a fi transferate. Modelele demo sunt deja selectabile în panoul
**Experiment NN** al aplicației.

Reproducere, cu un director nou pentru fiecare experiment:

```powershell
.\.venv\Scripts\python.exe -m cellab_ml.generate --automaton game_of_life --runs 60 --steps 15 --size 16 --seed 42 --output datasets/demo_gol_reprodus
.\.venv\Scripts\python.exe -m cellab_ml.train --dataset datasets/demo_gol_reprodus --output ml_runs/demo_gol_reprodus --epochs 8 --batch-size 32 --hidden 32 --seed 42 --device cpu
.\.venv\Scripts\python.exe -m cellab_ml.evaluate --dataset datasets/demo_gol_reprodus --checkpoint ml_runs/demo_gol_reprodus/best.pt --rollout-runs 9 --device cpu
```
