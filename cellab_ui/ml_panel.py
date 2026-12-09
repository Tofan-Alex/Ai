"""Antrenare la cerere și comparație pas cu pas, fără modificarea proiectului."""

import importlib.util
import json
import math
from pathlib import Path

from cellab import BinaryCodec, automaton_from_dict, automaton_to_dict
from .controller import ROOT, checked_state
from .presentation import label, legend_html, matrix_html


DEVICE_LABELS = {"auto": "Automat", "mps": "GPU Apple Silicon (MPS)", "cuda": "GPU NVIDIA (CUDA)", "cpu": "CPU"}


def _experiment_source(st, experiment):
    source = st.radio("Automatul pentru experiment", ["Automatul proiectului", "Automat nou (JSON)"],
                      horizontal=True, key="ml_source")
    if source == "Automatul proiectului":
        return experiment.definition, experiment.displayed, experiment.cursor
    st.caption("Introdu definiția regulilor și matricea inițială. Experimentul rămâne separat de proiectul deschis.")
    st.session_state.setdefault("ml_definition", json.dumps(automaton_to_dict(experiment.definition), ensure_ascii=False, indent=2))
    st.session_state.setdefault("ml_initial", json.dumps(BinaryCodec(experiment.definition).decode(experiment.displayed)))
    text = st.text_area("Definiția automatului (JSON)", height=220, key="ml_definition")
    grid_text = st.text_area("Matricea inițială (JSON cu numele stărilor)", height=120, key="ml_initial")
    try:
        definition = automaton_from_dict(json.loads(text))
        initial = checked_state(definition, json.loads(grid_text))
    except (ValueError, TypeError) as error:
        st.error(f"Definiția sau matricea inițială nu este validă: {error}")
        return None
    st.markdown(legend_html(definition), unsafe_allow_html=True)
    return definition, initial, 0


def _training_panel(st, definition, running):
    from cellab_ml.common import DEVICE_CHOICES, fingerprint

    with st.expander("Generează date și antrenează un model"):
        st.caption("Fiecare exemplu este o pereche generația t → t+1, calculată de simulatorul exact. "
                   "Datele provin din mai multe configurații inițiale aleatoare, separate în train/validation/test.")
        for key, default in (("ml_train_runs", 60), ("ml_train_steps", 15), ("ml_train_size", 16),
                             ("ml_train_epochs", 8), ("ml_train_seed", 42)):
            st.session_state.setdefault(key, default)
        with st.container():
            columns = st.columns(3)
            runs = columns[0].number_input("Simulări inițiale distincte", 6, 2000, key="ml_train_runs")
            steps = columns[1].number_input("Pași maximi per simulare", 1, 100, key="ml_train_steps")
            size = columns[2].number_input("Latura matricelor de antrenare", 3, 64, key="ml_train_size")
            columns = st.columns(3)
            epochs = columns[0].number_input("Epoci de antrenare", 1, 200, key="ml_train_epochs")
            seed = columns[1].number_input("Seed pentru experiment", 0, 2**31 - 1, key="ml_train_seed")
            device = columns[2].selectbox("Dispozitiv de antrenare", DEVICE_CHOICES,
                                          format_func=DEVICE_LABELS.__getitem__, key="ml_train_device",
                                          help="Automat alege CUDA sau MPS când sunt disponibile și CPU în celelalte cazuri.")
            st.caption("Numărul maxim de tranziții este simulări × pași. "
                       "Generarea unei simulări se oprește la prima stare repetată; numărul efectiv poate fi mai mic.")
            submitted = st.button("Generează, antrenează și evaluează", key="ml_train_submit", disabled=running)
        if submitted:
            if importlib.util.find_spec("matplotlib") is None:
                st.error("Instalează dependențele ML: python -m pip install -r requirements-ml.txt")
                return
            progress = st.progress(0, text="Pregătesc experimentul…")

            def update(phase, fraction, message):
                start, weight = {"dataset": (0, .3), "training": (.3, .5), "evaluation": (.8, .2)}[phase]
                progress.progress(min(1., start + fraction * weight), text=message)

            try:
                from cellab_ml.workflow import train_automaton
                result = train_automaton(definition, ROOT, runs=int(runs), steps=int(steps), size=int(size),
                                         epochs=int(epochs), seed=int(seed), device=device, progress=update)
            except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
                progress.empty()
                st.error(f"Experimentul nu a putut fi finalizat: {error}")
            else:
                st.session_state.ml_training_result = result
                st.session_state.ml_checkpoint = Path(result["checkpoint"])
                st.session_state.pop("ml_result", None)
        result = st.session_state.get("ml_training_result")
        if result is not None and result["fingerprint"] == fingerprint(definition):
            training = result["training"]
            used_device = DEVICE_LABELS.get(training.get("device"))
            status = f"Model salvat. Dataset: {result['samples']} tranziții; epoca selectată: {training['best_epoch']}."
            if used_device:
                status += f" Antrenat pe {used_device}."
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

    with st.container() if standalone else st.expander("Experiment NN · comparație cu simulatorul exact"):
        st.caption("Generează date, antrenează un model și compară predicțiile cu simulatorul la fiecare pas.")
        if not standalone and not st.checkbox("Deschide experimentul NN", key="ml_enabled"):
            return
        if importlib.util.find_spec("torch") is None:
            st.info("Instalează dependențele ML: python -m pip install -r requirements-ml.txt")
            return
        if experiment.running:
            st.info("Pune simularea în pauză pentru antrenare și comparație.")
        source = _experiment_source(st, experiment)
        if source is None:
            return
        definition, initial, base_generation = source
        _training_panel(st, definition, experiment.running)
        checkpoints = sorted((ROOT / "ml_runs").glob("**/best.pt"))
        if not checkpoints:
            st.info("Nu există modele antrenate. Deschide «Generează date și antrenează un model» pentru a crea unul.")
            return
        if st.session_state.get("ml_checkpoint") not in checkpoints:
            st.session_state.ml_checkpoint = checkpoints[0]
        selected = st.selectbox("Model antrenat", checkpoints,
                                format_func=lambda path: str(path.relative_to(ROOT)), key="ml_checkpoint")
        _model_accuracy(st, selected, definition)
        st.session_state.setdefault("ml_steps", 5)
        steps = st.number_input("Pași preziși de rețea", min_value=1, max_value=1000, key="ml_steps")
        signature = (str(selected), selected.stat().st_mtime_ns, initial, definition, int(steps), base_generation)
        if st.button("Compară predicția NN", disabled=experiment.running, key="ml_compare"):
            if max(initial.height, initial.width) > 128:
                st.warning("Pentru comparația interactivă folosește o matrice de cel mult 128 × 128.")
                return
            try:
                from cellab_ml.model import load_model
                from cellab_ml.queries import compare_trajectory
                import torch

                torch.set_num_threads(2)
                progress = st.progress(0, text="Calculez evoluțiile…")
                model, _ = load_model(selected, definition)
                comparison = compare_trajectory(model, initial, int(steps),
                    progress=lambda done, total: progress.progress(done / total, text=f"Pași calculați: {done}/{total}"))
                progress.empty()
                st.session_state.ml_result = (signature, comparison)
            except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
                st.session_state.pop("ml_result", None)
                st.error(f"Comparația nu a putut fi efectuată: {error}")
                return
        result = st.session_state.get("ml_result")
        if result is None or result[0] != signature:
            return
        comparison = result[1]
        frame_key = f"ml_frame_{int(steps)}"
        st.session_state.setdefault(frame_key, int(steps))
        frame = st.slider("Pas afișat în comparație", 0, int(steps), key=frame_key)
        from cellab_ml.common import to_array, to_state
        from cellab import AutomatonDefinition, Boundary, Neighborhood

        exact, predicted = comparison.exact[frame], comparison.predicted[frame]
        mismatch = to_array(exact) != to_array(predicted)
        error_definition = AutomatonDefinition(1, "Celule greșite", ("DEAD", "FIRE"),
                                               Neighborhood(), Boundary("fixed", "DEAD"), (), "keep")
        errors = to_state(mismatch.astype("uint8"), error_definition)
        for column, title, state, state_definition in zip(
                st.columns(3), ("Simulator exact", "Predicție NN", "Celule greșite"),
                (exact, predicted, errors), (definition, definition, error_definition)):
            with column:
                st.markdown(f"**{title}**")
                st.markdown(matrix_html(state, state_definition, base_generation + frame), unsafe_allow_html=True)
        accuracy = float((~mismatch).mean())
        st.metric("Acuratețe NN la pasul afișat", f"{accuracy:.2%}",
                  help="Celule prezise corect / total celule, comparând evoluția NN autonomă cu simulatorul exact.")
        st.caption(f"{int(mismatch.sum())} celule greșite la pasul {frame}. "
                   "Rețeaua folosește propriile predicții de la un pas la următorul.")
        if frame == 0:
            st.caption("La pasul 0 se afișează aceeași matrice inițială, înainte de orice predicție.")
        st.line_chart({"Pași": [row["step"] for row in comparison.rows],
                       "Evoluție NN autonomă": [row["cell_accuracy"] for row in comparison.rows],
                       "Un pas din starea exactă": [row["one_step_accuracy"] for row in comparison.rows]},
                      x="Pași", x_label="Pași de predicție")
        st.dataframe([{"Pas": row["step"], "Acuratețe evoluție NN": row["cell_accuracy"],
                       "Acuratețe un pas din starea exactă": row["one_step_accuracy"],
                       "Celule greșite": row["wrong_cells"], "Matrice identice": row["exact_matrix"]}
                      for row in comparison.rows], hide_index=True, width="stretch")
        st.caption("«Un pas din starea exactă» izolează eroarea unei tranziții. "
                   "«Evoluție NN autonomă» include acumularea erorilor din pașii anteriori.")
        _answers_panel(st, comparison, definition)
        codec = BinaryCodec(definition)
        st.download_button("Descarcă matricele la pasul afișat", json.dumps({
            "step": frame, "exact": codec.decode(exact), "predicted": codec.decode(predicted)}, ensure_ascii=False),
            file_name=f"comparatie_pas_{frame}.json", mime="application/json")
        report_path = selected.parent / "evaluation" / "report.json"
        if report_path.exists():
            st.download_button("Descarcă raportul de test JSON", report_path.read_bytes(),
                               file_name=f"{selected.parent.name}_report.json", mime="application/json")
