"""Antrenare la cerere și comparație pas cu pas, fără modificarea proiectului."""

import csv
import importlib.util
import json
import math
from io import StringIO
from pathlib import Path
from secrets import randbits

from cellab import BinaryCodec, SimulationHistory, automaton_from_dict, automaton_to_dict
from cellab.history import HistoryCorruptionError
from .controller import AUTOMATA, ROOT, checked_state, definition_for, random_grid
from .presentation import label, legend_html, matrix_html


DEVICE_LABELS = {"auto": "Automat", "mps": "GPU Apple Silicon (MPS)", "cuda": "GPU NVIDIA (CUDA)", "cpu": "CPU"}
MAX_COMPARISON_SIDE = 128


def _discard_comparison(st):
    result = st.session_state.pop("ml_result", None)
    if result is not None and isinstance(result[1].exact, SimulationHistory):
        result[1].close()


def _experiment_definition(st, experiment):
    source = st.radio("Automatul pentru experiment", ["Automatul proiectului", "Automat nou (JSON)"],
                      horizontal=True, key="ml_source")
    if source == "Automatul proiectului":
        return experiment.definition, experiment.slug
    st.session_state.setdefault("ml_definition", json.dumps(automaton_to_dict(experiment.definition), ensure_ascii=False, indent=2))
    text = st.text_area("Definiția automatului (JSON)", height=220, key="ml_definition")
    try:
        definition = automaton_from_dict(json.loads(text))
    except (ValueError, TypeError) as error:
        st.error(f"Definiția automatului nu este validă: {error}")
        return None
    st.markdown(legend_html(definition), unsafe_allow_html=True)
    slug = next((name for name in AUTOMATA if definition_for(name) == definition), None)
    return definition, slug


def _random_test_matrix(st, definition, slug):
    columns = st.columns(3)
    rows = columns[0].number_input("Linii", 1, MAX_COMPARISON_SIDE, 20, key="ml_test_rows")
    cols = columns[1].number_input("Coloane", 1, MAX_COMPARISON_SIDE, 20, key="ml_test_columns")
    seed = columns[2].number_input("Seed (opțional)", min_value=0, max_value=2**31 - 1, value=None,
                                   placeholder="Aleator la fiecare generare", key="ml_test_seed")
    density_label = "Copaci (%)" if slug == "forest_fire" else "Celule active (%)"
    density = st.slider(density_label, 0, 100, 65 if slug == "forest_fire" else 25,
                        key=f"ml_test_density_{slug}") / 100
    fire = st.slider("Foc inițial (%)", 0, 100, 2, key="ml_test_fire") / 100 if slug == "forest_fire" else .02
    settings = (slug, int(rows), int(cols), seed, density, fire)
    if st.button("Generează matricea de test", key="ml_generate_test"):
        used_seed = randbits(31) if seed is None else int(seed)
        try:
            grid = random_grid(slug, int(rows), int(cols), used_seed, density, fire)
            initial = checked_state(definition, grid)
        except ValueError as error:
            st.error(f"Matricea de test nu a putut fi generată. {error}")
            return None
        st.session_state.ml_generated_test = (settings, used_seed, initial)
    generated = st.session_state.get("ml_generated_test")
    if generated is None or settings != generated[0]:
        return None
    _, used_seed, initial = generated
    with st.expander(f"Matrice de test · {rows} × {cols} · seed {used_seed}", expanded=True):
        st.markdown(matrix_html(initial, definition, 0), unsafe_allow_html=True)
    return initial


def _comparison_start(st, experiment, definition, slug):
    st.subheader("Testează modelul pe o matrice")
    st.caption("Matricea de test este folosită pentru comparație. Antrenarea folosește datasetul generat separat.")
    project_source = st.session_state.ml_source == "Automatul proiectului"
    options = ["Matricea afișată în simulator"] if project_source else ["Matrice JSON"]
    if slug is not None:
        options.append("Matrice aleatoare")
    if project_source:
        options.append("Matrice JSON")
    if len(options) > 1:
        source_key = "ml_test_source" if project_source else "ml_test_custom_source"
        source = st.radio("Matrice de pornire", options, horizontal=True, key=source_key)
        if source == "Matricea afișată în simulator":
            return experiment.displayed, experiment.cursor
        if source == "Matrice aleatoare":
            initial = _random_test_matrix(st, definition, slug)
            return (initial, 0) if initial is not None else None
    st.session_state.setdefault("ml_initial", json.dumps(BinaryCodec(experiment.definition).decode(experiment.displayed)))
    grid_text = st.text_area("Matricea inițială (JSON cu numele stărilor)", height=120, key="ml_initial")
    try:
        return checked_state(definition, json.loads(grid_text)), 0
    except (ValueError, TypeError) as error:
        st.error(f"Matricea inițială nu este validă: {error}")
        return None


def _training_panel(st, definition, running):
    from cellab_ml.common import DEVICE_CHOICES, fingerprint
    from cellab_ml.workflow import (MAX_TRAIN_EPOCHS, MAX_TRAIN_RUNS, MAX_TRAIN_SIZE,
                                    MAX_TRAIN_STEPS, train_automaton, training_volume_error)

    with st.expander("Generează date și antrenează un model"):
        st.caption("Fiecare exemplu este o pereche generația t → t+1, calculată de simulatorul exact. "
                   "Datele provin din mai multe configurații inițiale aleatoare, separate în train/validation/test.")
        for key, default in (("ml_train_runs", 60), ("ml_train_steps", 15), ("ml_train_size", 16),
                             ("ml_train_epochs", 8), ("ml_train_seed", 42)):
            st.session_state.setdefault(key, default)
        with st.container():
            columns = st.columns(3)
            runs = columns[0].number_input("Simulări inițiale distincte", 6, MAX_TRAIN_RUNS, key="ml_train_runs")
            steps = columns[1].number_input("Pași maximi per simulare", 1, MAX_TRAIN_STEPS, key="ml_train_steps")
            size = columns[2].number_input("Latura matricelor de antrenare", 3, MAX_TRAIN_SIZE, key="ml_train_size")
            columns = st.columns(3)
            epochs = columns[0].number_input("Epoci de antrenare", 1, MAX_TRAIN_EPOCHS, key="ml_train_epochs")
            fixed_seed = columns[1].checkbox("Folosește un seed fix", key="ml_train_fixed_seed",
                                             help="Implicit, fiecare antrenare alege un seed aleator pentru matricile inițiale.")
            seed = columns[1].number_input("Seed pentru experiment", 0, 2**32 - 1, key="ml_train_seed",
                                           disabled=not fixed_seed)
            device = columns[2].selectbox("Dispozitiv de antrenare", DEVICE_CHOICES,
                                          format_func=DEVICE_LABELS.__getitem__, key="ml_train_device",
                                          help="Automat alege CUDA sau MPS când sunt disponibile și CPU în celelalte cazuri.")
            st.caption("Numărul maxim de tranziții este simulări × pași. "
                       "Generarea unei simulări se oprește la prima stare repetată; numărul efectiv poate fi mai mic.")
            volume_error = training_volume_error(runs, steps, size)
            if volume_error:
                st.warning(f"{volume_error} Redu numărul simulărilor, pașii sau latura matricelor.")
            submitted = st.button("Generează, antrenează și evaluează", key="ml_train_submit",
                                  disabled=running or volume_error is not None)
        if submitted:
            if importlib.util.find_spec("matplotlib") is None:
                st.error("Instalează dependențele ML: python -m pip install -r requirements-ml.txt")
                return
            progress = st.progress(0, text="Pregătesc experimentul…")
            last_dataset_percent = -1

            def update(phase, fraction, message):
                nonlocal last_dataset_percent
                if phase == "dataset":
                    percent = int(fraction * 100)
                    if percent == last_dataset_percent:
                        return
                    last_dataset_percent = percent
                start, weight = {"dataset": (0, .3), "training": (.3, .5), "evaluation": (.8, .2)}[phase]
                progress.progress(min(1., start + fraction * weight), text=message)

            try:
                result = train_automaton(definition, ROOT, runs=int(runs), steps=int(steps), size=int(size),
                                         epochs=int(epochs), seed=int(seed) if fixed_seed else None,
                                         device=device, progress=update)
            except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
                progress.empty()
                st.error(f"Experimentul nu a putut fi finalizat: {error}")
            else:
                st.session_state.ml_training_result = result
                st.session_state.ml_checkpoint = Path(result["checkpoint"])
                _discard_comparison(st)
        result = st.session_state.get("ml_training_result")
        if result is not None and result["fingerprint"] == fingerprint(definition):
            training = result["training"]
            used_device = DEVICE_LABELS.get(training.get("device"))
            status = f"Model salvat. Dataset: {result['samples']} tranziții; epoca selectată: {training['best_epoch']}."
            if used_device:
                status += f" Antrenat pe {used_device}."
            if "seed" in result:
                status += f" Seed folosit {result['seed']}."
            st.success(status)
            st.write({"Exemple pe partiții": result["split_samples"]})
            scores = result["evaluation"]["one_step"]["cnn"]
            st.write(f"Test independent · celule corecte: {scores['cell_accuracy']:.2%} · "
                     f"matrice integral corecte: {scores['exact_matrix_accuracy']:.2%} · "
                     f"macro-F1: {scores['macro_f1']:.4f}")
            st.caption("Modelul salvat poate fi reutilizat fără antrenare nouă pentru aceleași reguli.")


def _event_text(answer, event):
    if event == "stable":
        if answer["stable_from"] is not None:
            return f"Stabilă de la pasul {answer['stable_from']}"
        if answer["stable_impossible"]:
            return "Nu: evoluția intră într-un ciclu cu perioadă > 1"
        return f"Nedeterminată: nu s-a stabilizat până la pasul {answer['steps']}"
    if event == "cycle":
        cycle = answer["cycle"]
        return (f"Început: {cycle['start']}; perioadă: {cycle['period']}; detectat la pasul {cycle['detected_at']}"
                if cycle else f"Nu s-a detectat până la pasul {answer['steps']}")
    if answer["occurrence"] is not None:
        return f"Da, prima apariție la pasul {answer['occurrence']}"
    if answer["occurrence_impossible"]:
        return "Nu: ciclul detectat exclude apariția ulterioară"
    return f"Nu s-a găsit până la pasul {answer['steps']}; viitorul rămâne necunoscut"


def _model_accuracy(st, selected, definition):
    """Show held-out test scores for this checkpoint, never a stale report."""
    from cellab_ml.common import file_hash
    from cellab_ml.model import load_model

    st.markdown("**Acuratețea modelului selectat**")
    report_path = selected.parent / "evaluation" / "report.json"
    if not report_path.is_file():
        st.info("Modelul nu are un raport de test salvat. Apasă «Compară predicția NN» "
                "pentru a măsura acuratețea pe configurația curentă.")
        return
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("format_version") != 1 or report.get("checkpoint_sha256") != file_hash(selected):
            raise ValueError("Raportul de test nu corespunde versiunii selectate a modelului.")
        _, checkpoint = load_model(selected, definition)
        if report.get("dataset_manifest_sha256") != checkpoint["dataset_manifest_sha256"]:
            raise ValueError("Raportul de test aparține altui dataset.")
        scores = report["one_step"]["cnn"]
        values = [scores[key] for key in ("cell_accuracy", "exact_matrix_accuracy", "macro_f1")]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError("Raportul conține valori invalide pentru acuratețe.")
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, AttributeError) as error:
        st.warning(f"Acuratețea pe test nu poate fi afișată: {error}")
        return
    columns = st.columns(3)
    columns[0].metric("Acuratețe pe test", f"{values[0]:.2%}",
                      help="Procentul celulelor prezise corect la un pas, pe date nefolosite la antrenare.")
    columns[1].metric("Matrice integral corecte pe test", f"{values[1]:.2%}",
                      help="Procentul matricelor de test în care toate celulele au fost prezise corect.")
    columns[2].metric("Macro-F1 pe test", f"{values[2]:.4f}",
                      help="Scor între 0 și 1 care acordă aceeași importanță fiecărei clase prezente.")
    st.caption("Evaluare pe datele de test, separate de antrenare. "
               "Acuratețea pe test măsoară o singură tranziție; la predicții repetate, erorile se pot acumula.")


def _answers_panel(st, comparison, definition):
    from cellab_ml.queries import summarize_trajectory

    st.markdown("**Întrebări despre evoluție**")
    st.caption("Pașii sunt relativi la matricea de pornire a comparației. "
               "Concluziile NN descriu evoluția prezisă; răspunsurile exacte provin din simulator. "
               "Lipsa unui eveniment până la limita calculată nu înseamnă că nu va apărea niciodată.")
    cell_type = st.selectbox("Tipul X pentru numărare", definition.states, format_func=label, key="ml_count_state")
    target_text = st.text_area("Configurație căutată (opțional, matrice JSON cu aceleași dimensiuni)",
                               key="ml_target", height=90)
    try:
        target = checked_state(definition, json.loads(target_text)) if target_text.strip() else None
        exact = summarize_trajectory(comparison.exact, definition, cell_type=cell_type, target=target)
        predicted = summarize_trajectory(comparison.predicted, definition, cell_type=cell_type, target=target)
    except HistoryCorruptionError:
        raise
    except (ValueError, TypeError) as error:
        st.error(f"Configurația căutată nu este validă: {error}")
        return
    n = exact["steps"]
    rows = [
        {"Întrebare": f"Starea după {n} pași", "Simulator exact": f"Selectează pasul {n} în comparația de mai sus",
         "Predicție NN": f"Selectează pasul {n} în comparația de mai sus"},
        {"Întrebare": "Când devine stabilă?", "Simulator exact": _event_text(exact, "stable"),
         "Predicție NN": _event_text(predicted, "stable")},
        {"Întrebare": f"Câte celule {cell_type} sunt după {n} pași?", "Simulator exact": str(exact["count"]),
         "Predicție NN": str(predicted["count"])},
        {"Întrebare": "Intră într-un ciclu?", "Simulator exact": _event_text(exact, "cycle"),
         "Predicție NN": _event_text(predicted, "cycle")},
        {"Întrebare": "Apare configurația căutată?", "Simulator exact": _event_text(exact, "occurrence") if target else "Introdu configurația căutată",
         "Predicție NN": _event_text(predicted, "occurrence") if target else "Introdu configurația căutată"},
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


def render_ml_panel(experiment, *, standalone=False):
    import streamlit as st
    from cellab_ml.queries import MAX_COMPARISON_STEPS

    with st.container() if standalone else st.expander("Experiment NN · comparație cu simulatorul exact"):
        st.caption("Generează date, antrenează un model și compară predicțiile cu simulatorul la fiecare pas.")
        if not standalone and not st.checkbox("Deschide experimentul NN", key="ml_enabled"):
            return
        if importlib.util.find_spec("torch") is None:
            st.info("Instalează dependențele ML: python -m pip install -r requirements-ml.txt")
            return
        if experiment.running:
            st.info("Pune simularea în pauză pentru antrenare și comparație.")
        source = _experiment_definition(st, experiment)
        if source is None:
            return
        definition, slug = source
        _training_panel(st, definition, experiment.running)
        checkpoints = sorted((ROOT / "ml_runs").glob("**/best.pt"))
        start = _comparison_start(st, experiment, definition, slug)
        if not checkpoints:
            st.info("Nu există modele antrenate. Deschide «Generează date și antrenează un model» pentru a crea unul.")
            return
        if st.session_state.get("ml_checkpoint") not in checkpoints:
            st.session_state.ml_checkpoint = checkpoints[0]
        selected = st.selectbox("Model antrenat", checkpoints,
                                format_func=lambda path: str(path.relative_to(ROOT)), key="ml_checkpoint")
        _model_accuracy(st, selected, definition)
        if start is None:
            return
        initial, base_generation = start
        if max(initial.height, initial.width) > MAX_COMPARISON_SIDE:
            st.warning(f"Pentru comparația interactivă folosește o matrice de cel mult {MAX_COMPARISON_SIDE} × {MAX_COMPARISON_SIDE}.")
            return
        st.session_state.setdefault("ml_steps", 5)
        steps = int(st.number_input("Pași preziși de rețea", min_value=1,
                                    max_value=MAX_COMPARISON_STEPS, key="ml_steps"))
        signature = (str(selected), selected.stat().st_mtime_ns, initial, definition, steps, base_generation)
        frame_key = f"ml_frame_{steps}"
        frame_number_key = f"ml_frame_number_{steps}"
        if st.button("Compară predicția NN", disabled=experiment.running, key="ml_compare"):
            progress = st.progress(0, text="Calculez evoluțiile…")

            def update(done, total):
                if done == total or done % max(1, total // 100) == 0:
                    progress.progress(done / total, text=f"Pași calculați: {done}/{total}")

            try:
                from cellab_ml.model import load_model
                from cellab_ml.queries import compare_trajectory
                import torch

                _discard_comparison(st)
                torch.set_num_threads(2)
                model, _ = load_model(selected, definition)
                comparison = compare_trajectory(model, initial, steps, progress=update)
                st.session_state.ml_result = (signature, comparison)
                st.session_state[frame_key] = st.session_state[frame_number_key] = steps
            except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
                st.error(f"Comparația nu a putut fi efectuată: {error}")
                return
            finally:
                progress.empty()
        result = st.session_state.get("ml_result")
        if result is None or result[0] != signature or not isinstance(result[1].exact, SimulationHistory):
            return
        try:
            _comparison_results(st, result[1], definition, base_generation, selected, frame_key, frame_number_key)
        except (HistoryCorruptionError, OSError):
            st.error("Istoricul comparației nu poate fi citit. Apasă din nou «Compară predicția NN».")


def _comparison_results(st, comparison, definition, base_generation, selected, frame_key, frame_number_key):
    from cellab import AutomatonDefinition, Boundary, Neighborhood
    from cellab_ml.common import to_array, to_state

    steps = len(comparison.rows)
    st.session_state.setdefault(frame_key, steps)
    st.session_state.setdefault(frame_number_key, st.session_state[frame_key])

    def sync_frame(source, target):
        st.session_state[target] = st.session_state[source]

    navigation = st.columns([3, 1])
    frame = navigation[0].slider("Pas afișat în comparație", 0, steps, key=frame_key,
                                 on_change=sync_frame, args=(frame_key, frame_number_key))
    navigation[1].number_input("Mergi la pasul", 0, steps, key=frame_number_key,
                               on_change=sync_frame, args=(frame_number_key, frame_key))
    exact = comparison.exact.get_binary_state(frame)
    predicted = comparison.predicted.get_binary_state(frame)
    mismatch = to_array(exact) != to_array(predicted)
    error_definition = AutomatonDefinition(1, "Celule greșite", ("DEAD", "FIRE"),
                                           Neighborhood(), Boundary("fixed", "DEAD"), (), "keep")
    errors = to_state(mismatch.astype("uint8"), error_definition)
    for column, title, state, state_definition in zip(
            st.columns(3), ("Simulator exact", "Predicție NN", "Celule greșite"),
            (exact, predicted, errors), (definition, definition, error_definition)):
        column.markdown(f"**{title}**")
        column.markdown(matrix_html(state, state_definition, base_generation + frame), unsafe_allow_html=True)
    accuracy = float((~mismatch).mean())
    metrics = st.columns(3)
    metrics[0].metric("Acuratețe NN la pasul afișat", f"{accuracy:.2%}",
                      help="Proporția celulelor în care predicția autonomă coincide cu simulatorul exact.")
    metrics[1].metric("Celule greșite la pasul afișat", f"{int(mismatch.sum())} / {mismatch.size}")
    first_error = next((row["step"] for row in comparison.rows if row["wrong_cells"]), None)
    metrics[2].metric("Primul pas cu diferențe", first_error if first_error is not None else "—")
    if frame == 0:
        st.caption("La pasul 0 se afișează aceeași matrice inițială, înainte de orice predicție.")
    if frame != steps:
        st.caption(f"La pasul final ({steps}), acuratețea NN este {comparison.rows[-1]['cell_accuracy']:.2%}.")
    st.line_chart({"Pași": [row["step"] for row in comparison.rows],
                   "Evoluție NN autonomă": [row["cell_accuracy"] for row in comparison.rows],
                   "Un pas din starea exactă": [row["one_step_accuracy"] for row in comparison.rows]},
                  x="Pași", x_label="Pași de predicție")
    st.caption("Evoluția autonomă alimentează rețeaua cu propriile predicții. "
               "Curba «Un pas din starea exactă» folosește matricea simulatorului de la pasul anterior.")
    with st.expander("Rezultatele pentru fiecare pas"):
        st.dataframe([{"Pas": row["step"], "Acuratețe evoluție NN": row["cell_accuracy"],
                       "Acuratețe un pas din starea exactă": row["one_step_accuracy"],
                       "Celule greșite": row["wrong_cells"], "Matrice identice": row["exact_matrix"]}
                      for row in comparison.rows], hide_index=True, width="stretch")
        csv_output = StringIO()
        writer = csv.DictWriter(csv_output, fieldnames=list(comparison.rows[0]))
        writer.writeheader()
        writer.writerows(comparison.rows)
        st.download_button("Descarcă rezultatele CSV", csv_output.getvalue(),
                           file_name="comparatie_nn.csv", mime="text/csv")
    _answers_panel(st, comparison, definition)
    codec = BinaryCodec(definition)
    st.download_button("Descarcă matricele la pasul afișat", json.dumps({
        "step": frame, "initial": codec.decode(comparison.exact.get_binary_state(0)), "exact": codec.decode(exact),
        "predicted": codec.decode(predicted)}, ensure_ascii=False),
        file_name=f"comparatie_pas_{frame}.json", mime="application/json")
    report_path = selected.parent / "evaluation" / "report.json"
    if report_path.exists():
        st.download_button("Descarcă raportul de test JSON", report_path.read_bytes(),
                           file_name=f"{selected.parent.name}_report.json", mime="application/json")
