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
    slug = next((name for name in AUTOMATA if definition_for(name) == definition), "custom")
    return definition, slug


def _random_test_matrix(st, definition, slug):
    columns = st.columns(3)
    rows = columns[0].number_input("Linii", 1, MAX_COMPARISON_SIDE, 20, key="ml_test_rows")
    cols = columns[1].number_input("Coloane", 1, MAX_COMPARISON_SIDE, 20, key="ml_test_columns")
    seed = columns[2].number_input("Seed (opțional)", min_value=0, max_value=2**31 - 1, value=None,
                                   placeholder="Aleator la fiecare generare", key="ml_test_seed")
    density_label = ("Copaci (%)" if slug == "forest_fire" else
                     "Celule în celelalte stări (%)" if slug == "custom" else "Celule active (%)")
    density = st.slider(density_label, 0, 100, 65 if slug == "forest_fire" else 25,
                        key=f"ml_test_density_{slug}") / 100
    fire = st.slider("Foc inițial (%)", 0, 100, 2, key="ml_test_fire") / 100 if slug == "forest_fire" else .02
    settings = (definition, slug, int(rows), int(cols), seed, density, fire)
    if st.button("Generează matricea de test", key="ml_generate_test"):
        used_seed = randbits(31) if seed is None else int(seed)
        try:
            grid = random_grid(slug, int(rows), int(cols), used_seed, density, fire, definition=definition)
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
            validation_metric = st.empty()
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
                                         device=device, progress=update,
                                         validation_progress=lambda row: validation_metric.metric(
                                             f"Acuratețe validation CNN · epoca {row['epoch']}",
                                             f"{row['validation_cell_accuracy']:.2%}"))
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
            if "best_validation_accuracy" in training:
                cols = st.columns(2)
                cols[0].metric("Validation CNN · epoca selectată", f"{training['best_validation_accuracy']:.2%}")
                cols[1].metric("Validation Naive Bayes", f"{training['naive_bayes']['validation']['cell_accuracy']:.2%}")
            st.write({"Exemple pe partiții": result["split_samples"]})
            scores = result["evaluation"]["one_step"]["cnn"]
            st.write(f"Test independent · celule corecte: {scores['cell_accuracy']:.2%} · "
                     f"matrice integral corecte: {scores['exact_matrix_accuracy']:.2%} · "
                     f"macro-F1: {scores['macro_f1']:.4f}")
            st.caption("CNN și Naive Bayes folosesc aceleași tranziții train; datele validation/test nu antrenează modelele. "
                       "Naive Bayes învață din cele nouă celule observate, fără să citească regulile de tranziție.")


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
    bayes_scores = bayes_validation = None
    if "naive_bayes" in report["one_step"]:
        from cellab_ml.naive_bayes import load_naive_bayes
        try:
            _, metadata = load_naive_bayes(selected.parent, definition, checkpoint["dataset_manifest_sha256"])
            if metadata["sha256"] != report.get("naive_bayes_sha256"):
                raise ValueError("Raportul Naive Bayes nu corespunde modelului salvat.")
            bayes_scores = report["one_step"]["naive_bayes"]
            bayes_validation = metadata["validation"]["cell_accuracy"]
        except (ValueError, OSError, KeyError) as error:
            st.warning(str(error))
    with st.expander("Evaluarea modelelor · validation și test"):
        st.caption("Aceste scoruri măsoară un singur pas pe date separate de antrenare. "
                   "Scorurile matricei alese apar mai jos, în comparația pas cu pas.")
        columns = st.columns(2)
        with columns[0].container(border=True):
            st.markdown("**CNN · rețea neuronală**")
            st.metric("Acuratețe pe test", f"{values[0]:.2%}")
            if "validation_accuracy" in checkpoint:
                st.metric("Validation CNN · model selectat", f"{checkpoint['validation_accuracy']:.2%}")
            st.caption(f"Matrice integral corecte: {values[1]:.2%} · Macro-F1: {values[2]:.4f}")
        with columns[1].container(border=True):
            st.markdown("**Naive Bayes**")
            if bayes_scores is not None:
                st.metric("Acuratețe Naive Bayes pe test", f"{bayes_scores['cell_accuracy']:.2%}")
                st.metric("Validation Naive Bayes · model selectat", f"{bayes_validation:.2%}")
                st.caption(f"Matrice integral corecte: {bayes_scores['exact_matrix_accuracy']:.2%} · "
                           f"Macro-F1: {bayes_scores['macro_f1']:.4f}")
            else:
                st.caption("Nu există un raport de test compatibil pentru Naive Bayes.")


def _answers_panel(st, comparison, definition):
    st.markdown("**Întrebări despre evoluție · analiză independentă**")
    st.caption("Analiza continuă în fundal până la primul ciclu, indiferent de pasul afișat sau de numărul "
               "de cadre pregătite pentru slideshow. După detectarea ciclului, pașii mari se rezolvă direct. "
               "CNN și Naive Bayes descriu propriile predicții; simulatorul oferă referința exactă.")
    analysis = comparison.ensure_analysis()
    if analysis is None:
        st.info("Recalculează comparația pentru a porni analiza independentă.")
        return
    matrix_step = int(st.number_input("Pasul X pentru matrice", 0, 10**12,
                                    value=10, key="ml_matrix_query_step",
                                    help="Independent de pașii preziși pentru slideshow și de pasul Y folosit la numărare."))
    controls = st.columns(2)
    if st.session_state.get("ml_count_state") not in definition.states:
        st.session_state.ml_count_state = definition.states[0]
    cell_type = controls[0].selectbox("Tipul X pentru numărare", definition.states,
                                      format_func=label, key="ml_count_state")
    requested = int(controls[1].number_input("Pasul Y pentru numărarea celulelor", 0, 10**12,
                                             value=10, key="ml_query_step"))
    target_text = st.text_area("Configurație căutată (opțional, matrice JSON cu aceleași dimensiuni)",
                               key="ml_target", height=90)
    try:
        target = checked_state(definition, json.loads(target_text)) if target_text.strip() else None
        answers = analysis.snapshot(requested, cell_type, target)
        matrix_answers = analysis.snapshot(matrix_step, cell_type)
    except (HistoryCorruptionError, OSError) as error:
        st.error(f"Istoricul analizei nu poate fi citit. Recalculează comparația. {error}")
        return
    except (ValueError, TypeError) as error:
        st.error(f"Configurația căutată nu este validă: {error}")
        return
    if analysis.finished.is_set():
        if analysis.cancelled.is_set():
            st.caption("Analiză oprită. Răspunsurile deja calculate rămân disponibile. Recalculează comparația pentru a relua analiza.")
        elif all(answer["cycle"] is not None for answer in answers.values()):
            st.success("Analiză încheiată: ciclurile au fost detectate. Pașii mari nu mai necesită simulare.")
    else:
        st.caption("Se calculează în fundal · " + " · ".join(
            f"{name}: {answer['steps']} pași" for name, answer in answers.items()))
    if st.button("Oprește analiza în fundal", key=f"analysis_stop_{id(comparison)}",
                  disabled=analysis.finished.is_set()):
        analysis.stop()
    questions = [f"Cum arată matricea după {matrix_step} pași?", "Când devine stabilă?",
                 f"Câte celule {cell_type} sunt după {requested} pași?", "Intră într-un ciclu?",
                 "Apare configurația căutată?"]
    rows = [{"Întrebare": question} for question in questions]
    for name, answer in answers.items():
        waiting = ("Oprită înainte de a afla răspunsul" if answer["cancelled"] else "Se calculează în fundal…")
        if answer["error"]:
            st.error(f"Analiza {name}: {answer['error']}")
            waiting = "Calcul eșuat; reia comparația"
        values = ["Disponibilă mai jos / pentru descărcare" if matrix_answers[name]["state"] is not None else waiting,
                  _event_text(answer, "stable") if answer["cycle"] else waiting,
                  str(answer["count"]) if answer["count"] is not None else waiting,
                  _event_text(answer, "cycle") if answer["cycle"] else waiting,
                  (_event_text(answer, "occurrence") if answer["occurrence"] is not None or answer["cycle"]
                   else waiting) if target is not None else "Introdu configurația căutată"]
        for row, value in zip(rows, values):
            row[name] = value
    st.dataframe(rows, hide_index=True, width="stretch")
    show_key = "ml_query_show_matrices"
    show = st.checkbox("Arată matricile calculate pentru pasul X", key=show_key)
    columns = st.columns(len(matrix_answers))
    for column, (name, answer) in zip(columns, matrix_answers.items()):
        with column:
            if answer["state"] is None:
                continue
            if show:
                from .canvas import render_matrix
                st.markdown(f"**{name} · pasul {matrix_step}**")
                render_matrix(answer["state"], definition, matrix_step,
                              key=f"query_{id(comparison)}_{name}", max_height=200)
            st.download_button(f"Descarcă matricea · {name}",
                               json.dumps(BinaryCodec(definition).decode(answer["state"]), ensure_ascii=False),
                               file_name=f"{name}_pas_{matrix_step}.json", mime="application/json",
                               key=f"query_download_{id(comparison)}_{name}")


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
        bayes_paths = [selected.parent / name for name in ("naive_bayes.json", "naive_bayes.npz")]
        if not all(path.exists() for path in bayes_paths):
            st.info("Acest CNN nu are încă un model Naive Bayes. Antrenările noi salvează ambele modele pe aceleași date.")
            config_path = selected.parent / "config.json"
            if config_path.is_file() and st.button("Antrenează Naive Bayes pe datasetul acestui CNN",
                                                   key="ml_train_bayes", disabled=experiment.running):
                try:
                    from cellab_ml.naive_bayes import train_naive_bayes
                    from cellab_ml.model import load_model
                    _, checkpoint = load_model(selected, definition)
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    train_naive_bayes(config["dataset"], selected.parent,
                                      expected_manifest_hash=checkpoint["dataset_manifest_sha256"])
                except (ValueError, OSError, RuntimeError, KeyError) as error:
                    st.error(f"Naive Bayes nu a putut fi antrenat: {error}")
                else:
                    _discard_comparison(st)
                    st.rerun()
        if start is None:
            return
        initial, base_generation = start
        if max(initial.height, initial.width) > MAX_COMPARISON_SIDE:
            st.warning(f"Pentru comparația interactivă folosește o matrice de cel mult {MAX_COMPARISON_SIDE} × {MAX_COMPARISON_SIDE}.")
            return
        st.session_state.setdefault("ml_steps", 5)
        steps = int(st.number_input("Pași preziși de rețea", min_value=1,
                                    max_value=MAX_COMPARISON_STEPS, key="ml_steps"))
        signature = (str(selected), selected.stat().st_mtime_ns, initial, definition, steps, base_generation,
                     tuple(path.stat().st_mtime_ns if path.exists() else None for path in bayes_paths))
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
                model, checkpoint = load_model(selected, definition)
                bayes_model = None
                if any(path.exists() for path in bayes_paths):
                    from cellab_ml.naive_bayes import load_naive_bayes
                    bayes_model, _ = load_naive_bayes(selected.parent, definition, checkpoint["dataset_manifest_sha256"])
                comparison = compare_trajectory(model, initial, steps, progress=update, bayes_model=bayes_model)
                st.session_state.ml_result = (signature, comparison)
                st.session_state[frame_key] = st.session_state[frame_number_key] = steps
            except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
                st.error(f"Comparația nu a putut fi efectuată: {error}")
                return
            finally:
                progress.empty()
        result = st.session_state.get("ml_result")
        if result is None:
            return
        if result[0] != signature or not isinstance(result[1].exact, SimulationHistory):
            _discard_comparison(st)
            return
        try:
            _comparison_results(st, result[1], definition, base_generation, selected, frame_key, frame_number_key)
        except (HistoryCorruptionError, OSError):
            st.error("Istoricul comparației nu poate fi citit. Apasă din nou «Compară predicția NN».")


def _comparison_frame(st, comparison, definition, base_generation, selected, frame_key, frame_number_key):
    from .playback import FramePlayback
    from .comparison_player import render_player

    steps = len(comparison.rows)
    playback_key = f"{frame_key}_playback"
    identity_key = f"{frame_key}_comparison"
    if st.session_state.get(identity_key) != id(comparison):
        st.session_state[playback_key] = FramePlayback(frame=steps)
        st.session_state[identity_key] = id(comparison)
    playback = st.session_state[playback_key]

    def sync_widgets():
        st.session_state[frame_key] = playback.frame
        st.session_state[frame_number_key] = playback.frame

    sync_widgets()
    render_player(comparison, definition, base_generation, playback,
                  key=f"{frame_key}_navigation_{id(comparison)}", on_update=sync_widgets)


def _comparison_results(st, comparison, definition, base_generation, selected, frame_key, frame_number_key):
    # Only the small playback region reruns when navigating or animating.
    @st.fragment
    def frame_panel():
        _comparison_frame(st, comparison, definition, base_generation, selected, frame_key, frame_number_key)

    frame_panel()
    st.markdown("### Evoluția acurateții")
    curves = {"Pași": [row["step"] for row in comparison.rows],
                   "Evoluție NN autonomă": [row["cell_accuracy"] for row in comparison.rows],
                   "Un pas din starea exactă": [row["one_step_accuracy"] for row in comparison.rows]}
    if comparison.bayes is not None:
        curves["Evoluție Naive Bayes autonomă"] = [row["bayes_cell_accuracy"] for row in comparison.rows]
        curves["Naive Bayes · un pas din starea exactă"] = [row["bayes_one_step_accuracy"] for row in comparison.rows]
    st.line_chart(curves, x="Pași", x_label="Pași de predicție")
    st.caption("Evoluția autonomă alimentează rețeaua cu propriile predicții. "
               "Curba «Un pas din starea exactă» folosește matricea simulatorului de la pasul anterior.")
    with st.expander("Rezultatele pentru fiecare pas"):
        table = [{"Pas": row["step"], "Acuratețe evoluție NN": row["cell_accuracy"],
                       "Acuratețe un pas din starea exactă": row["one_step_accuracy"],
                       "Celule greșite": row["wrong_cells"], "Matrice identice": row["exact_matrix"]}
                      for row in comparison.rows]
        if comparison.bayes is not None:
            for entry, row in zip(table, comparison.rows):
                entry.update({"Acuratețe Naive Bayes": row["bayes_cell_accuracy"],
                              "Naive Bayes · un pas": row["bayes_one_step_accuracy"],
                              "Celule greșite · Naive Bayes": row["bayes_wrong_cells"],
                              "Matrice identice · Naive Bayes": row["bayes_exact_matrix"]})
        st.dataframe(table, hide_index=True, width="stretch")
        csv_output = StringIO()
        writer = csv.DictWriter(csv_output, fieldnames=list(comparison.rows[0]))
        writer.writeheader()
        writer.writerows(comparison.rows)
        st.download_button("Descarcă rezultatele CSV", csv_output.getvalue(),
                           file_name="comparatie_nn.csv", mime="text/csv")
    # Queries refresh independently of both the timeline and the static exports.
    @st.fragment(run_every=.5)
    def answers_panel():
        _answers_panel(st, comparison, definition)

    answers_panel()
    report_path = selected.parent / "evaluation" / "report.json"
    if report_path.exists():
        st.download_button("Descarcă raportul de test JSON", report_path.read_bytes(),
                           file_name=f"{selected.parent.name}_report.json", mime="application/json")
