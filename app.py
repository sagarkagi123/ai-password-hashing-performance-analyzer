"""Streamlit dashboard.  Start with:  streamlit run app.py"""

# Worker processes created by multiprocessing re-read this file under another
# name. The heavy imports are skipped there so that workers start quickly and
# the measured parallel time is not inflated.
if __name__ == "__main__":
    import pandas as pd
    import streamlit as st

    import ai_prediction as ai
    from benchmark import DATASET_PATH, build_configurations, machine_info, run_benchmark
    from parallel_hashing import available_processors, run_parallel
    from performance_metrics import compute_metrics
    from serial_hashing import generate_passwords, hash_password, run_serial
    from utils import visualization as viz
    from utils.report import build_report, metric_rows

MAX_TOTAL_WORK = 50_000_000


def read_data():
    """Benchmark data, or None if it has not been collected."""
    try:
        return ai.load_dataset()
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


def read_model():
    """(bundle, None) on success, otherwise (None, reason)."""
    try:
        return ai.load_model(), None
    except Exception as error:  # shown to the user in the page
        return None, str(error)


def dashboard_page():
    st.title("AI-Based Password Hashing Performance Analyzer")
    st.write("Compare serial and parallel SHA-256 hashing, measure parallel "
             "performance, and let a Decision Tree recommend an execution mode.")
    data = read_data()
    bundle, _ = read_model()
    history = st.session_state["history"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Logical processors", available_processors())
    c2.metric("Benchmark records", 0 if data is None else len(data))
    c3.metric("Model test accuracy",
              f"{bundle['accuracy']:.0%}" if bundle else "Not trained")
    c4.metric("Runs this session", len(history))

    if history:
        st.metric("Best speedup this session",
                  f"{max(r['speedup'] for r in history):.2f}x")
    if bundle and not ai.machine_matches(bundle):
        st.warning("The saved model was trained on data from another computer. "
                   "Open AI Analysis and run the benchmark on this one.")

    st.subheader("How it works")
    st.markdown(
        "1. **Input generation** creates random test passwords.\n"
        "2. **Serial mode** hashes them one after another in one process.\n"
        "3. **Parallel mode** divides them among several processes.\n"
        "4. **Metrics** compare speedup, efficiency, cost and throughput.\n"
        "5. **AI analysis** predicts the faster mode from workload and process count.")


def hashing_page():
    st.title("Hashing Module")
    st.info("Use test passwords only. Fast SHA-256 is used here to study "
            "performance. Real systems should store passwords with a slow, salted "
            "algorithm such as Argon2, scrypt, bcrypt or PBKDF2.")
    password = st.text_input("Test password", type="password")
    salt = st.text_input("Salt", value="demo-salt")
    rounds = st.number_input("SHA-256 rounds", 1, 100_000, 1)
    if password:
        st.write("SHA-256 hash:")
        st.code(hash_password(password, salt, int(rounds)))

    st.subheader("Generate sample hashes")
    count = st.slider("Number of random passwords", 1, 100, 5)
    if st.button("Generate"):
        samples = generate_passwords(count)
        table = pd.DataFrame({
            "password": samples,
            "sha256": [hash_password(p, salt, int(rounds)) for p in samples],
        })
        st.dataframe(table, hide_index=True)
        st.download_button("Download hashes (CSV)", table.to_csv(index=False),
                           "sample_hashes.csv", "text/csv")


def execution_page():
    st.title("Serial and Parallel Execution")
    cpus = available_processors()
    c1, c2, c3 = st.columns(3)
    operations = int(c1.number_input(
        "Number of passwords", 1, 1_000_000, 10_000, step=1000))
    rounds = int(c2.number_input(
        "SHA-256 rounds per password", 1, 10_000, 100,
        help="More rounds means more CPU work for every password."))
    processes = int(c3.slider("Processes (parallel mode)", 2, max(4, cpus),
                              max(2, min(4, cpus))))
    if processes > cpus:
        st.caption(f"This computer has {cpus} logical processors, so extra "
                   "processes will share them.")

    b1, b2, b3 = st.columns(3)
    serial_clicked = b1.button("Run serial")
    parallel_clicked = b2.button("Run parallel")
    both_clicked = b3.button("Run both", type="primary")

    if serial_clicked or parallel_clicked or both_clicked:
        if operations * rounds > MAX_TOTAL_WORK:
            st.error(f"Workload too large: passwords x rounds must be at most "
                     f"{MAX_TOTAL_WORK:,}.")
            return
        with st.spinner("Hashing..."):
            passwords = generate_passwords(operations)
            if serial_clicked or both_clicked:
                hashes, seconds = run_serial(passwords, rounds=rounds)
                st.session_state["serial"] = {
                    "key": (operations, rounds), "time": seconds, "hashes": hashes}
            if parallel_clicked or both_clicked:
                hashes, seconds = run_parallel(passwords, processes, rounds=rounds)
                st.session_state["parallel"] = {
                    "key": (operations, rounds), "processes": processes,
                    "time": seconds, "hashes": hashes}
        record_result()

    # Only show results that belong to the current inputs.
    serial = st.session_state.get("serial")
    parallel = st.session_state.get("parallel")
    serial = serial if serial and serial["key"] == (operations, rounds) else None
    parallel = (parallel if parallel and parallel["key"] == (operations, rounds)
                and parallel["processes"] == processes else None)

    left, right = st.columns(2)
    left.metric("Serial time", f"{serial['time']:.4f} s" if serial else "Not run")
    right.metric("Parallel time",
                 f"{parallel['time']:.4f} s" if parallel else "Not run")

    if not (serial and parallel):
        st.info("Run both modes with the same inputs to see the performance metrics.")
        return
    if serial["hashes"] != parallel["hashes"]:
        st.error("The serial and parallel hashes differ.")
        return
    st.success(f"Verified: both modes produced the same {operations:,} hashes.")

    result = compute_metrics(operations, processes, serial["time"], parallel["time"])
    result["rounds"] = rounds
    st.subheader("Performance metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Speedup", f"{result['speedup']:.2f}x")
    m2.metric("Efficiency", f"{result['efficiency']:.1%}")
    m3.metric("Cost", f"{result['cost']:.3f}")
    m4.metric("Overhead", f"{result['overhead']:.3f}")
    st.caption("Speedup = Ts / Tp. Efficiency = Speedup / p. Cost = p x Tp "
               "(processor-seconds). Overhead = Cost - Ts.")
    st.write(f"**Faster in this run: {result['better']}**")

    left, right = st.columns(2)
    left.pyplot(viz.time_chart(result))
    right.pyplot(viz.throughput_chart(result))


def record_result():
    """Add a result to the history when a matching serial/parallel pair exists."""
    serial = st.session_state.get("serial")
    parallel = st.session_state.get("parallel")
    if not serial or not parallel or serial["key"] != parallel["key"]:
        return
    if serial["hashes"] != parallel["hashes"]:
        return
    operations, rounds = serial["key"]
    result = compute_metrics(
        operations, parallel["processes"], serial["time"], parallel["time"])
    result["rounds"] = rounds
    history = st.session_state["history"]
    if not history or history[-1] != result:
        history.append(result)


def ai_page():
    st.title("AI Analysis and Recommendation")

    with st.expander("Collect benchmark data and train the model",
                     expanded=not DATASET_PATH.exists()):
        mode = st.radio("Benchmark size", ["quick", "full"], horizontal=True)
        st.write(f"{len(build_configurations(mode))} workload configurations. "
                 "Close other heavy programs and keep the laptop plugged in. "
                 "The full run takes several minutes.")
        st.caption("This replaces dataset/performance_data.csv.")
        if st.button("Run benchmark and train"):
            bar = st.progress(0.0)
            try:
                run_benchmark(mode, progress=lambda done, total, message:
                              bar.progress(done / total, text=message))
                ai.train_model()
                st.success("Benchmark finished and model trained.")
            except Exception as error:
                st.error(str(error))

    bundle, reason = read_model()
    if bundle is None:
        st.warning(reason)
        return

    st.subheader("Predict before running")
    cpus = available_processors()
    c1, c2, c3 = st.columns(3)
    operations = int(c1.number_input(
        "Number of passwords", 1, 1_000_000, 100_000, step=1000, key="ai_ops"))
    rounds = int(c2.number_input(
        "SHA-256 rounds", 1, 10_000, 1, key="ai_rounds"))
    processes = int(c3.slider("Processes", 2, max(4, cpus),
                              max(2, min(4, cpus)), key="ai_processes"))

    prediction = ai.predict(bundle, operations, rounds, processes)
    st.success(f"Recommendation: **{prediction['prediction']} execution**")
    st.write(prediction["explanation"])
    for warning in prediction["warnings"]:
        st.warning(warning)
    st.write(f"In the matching branch of the tree, {prediction['confidence']:.0%} of "
             f"{prediction['leaf_samples']} training runs were "
             f"{prediction['prediction'].lower()}-faster.")
    st.markdown("**Rules the model followed**")
    for rule in prediction["rules"]:
        st.markdown(f"- {rule}")

    if st.button("Check this prediction by measuring"):
        if operations * rounds > MAX_TOTAL_WORK:
            st.error(f"passwords x rounds must be at most {MAX_TOTAL_WORK:,}.")
        else:
            with st.spinner("Measuring both modes..."):
                passwords = generate_passwords(operations)
                _, serial_time = run_serial(passwords, rounds=rounds)
                _, parallel_time = run_parallel(passwords, processes, rounds=rounds)
            measured = compute_metrics(operations, processes, serial_time, parallel_time)
            text = (f"Serial {serial_time:.4f} s, parallel {parallel_time:.4f} s. "
                    f"{measured['better']} was faster.")
            if measured["better"] == prediction["prediction"]:
                st.success(text + " The prediction was correct.")
            else:
                st.error(text + " The prediction was wrong for this run.")

    st.subheader("Model evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test accuracy", f"{bundle['accuracy']:.1%}")
    m2.metric("Baseline accuracy", f"{bundle['baseline_accuracy']:.1%}")
    m3.metric("Cross-validation", f"{bundle['cv_mean']:.1%}")
    st.caption(f"Trained on {bundle['train_size']} configurations and tested on "
               f"{bundle['test_size']} unseen ones. The baseline always guesses the "
               "most common answer, so a useful model should beat it.")
    st.pyplot(viz.confusion_chart(bundle["confusion_matrix"], ai.CLASSES))
    st.pyplot(viz.tree_chart(bundle["model"], ai.FEATURES))


def visualization_page():
    st.title("Visualization")
    data = read_data()
    if data is None:
        st.info("No benchmark data yet. Open AI Analysis and run the benchmark.")
        return

    processes = st.selectbox("Processes", sorted(data["processes"].unique()))
    round_options = sorted(data["rounds"].unique())
    rounds = st.selectbox("SHA-256 rounds", round_options,
                          index=len(round_options) - 1)
    st.pyplot(viz.workload_chart(data, processes, rounds))
    st.pyplot(viz.winner_map(data, processes))

    st.subheader("Scaling with more processes")
    sizes = sorted(data[data["rounds"] == rounds]["operations"].unique())
    operations = st.selectbox("Number of passwords", sizes, index=len(sizes) - 1)
    left, right = st.columns(2)
    left.pyplot(viz.scaling_chart(data, operations, rounds, "speedup"))
    right.pyplot(viz.scaling_chart(data, operations, rounds, "efficiency"))

    st.subheader("Benchmark data")
    st.dataframe(data, hide_index=True)


def report_page():
    st.title("Report")
    data = read_data()
    history = st.session_state["history"]

    if history:
        result = history[-1]
        st.subheader("Latest comparison")
        st.table(pd.DataFrame(
            [(name, str(value)) for name, value in metric_rows(result)],
            columns=["Measure", "Value"]))
        bundle, _ = read_model()
        prediction = (ai.predict(bundle, result["operations"], result["rounds"],
                                 result["processes"]) if bundle else None)
        st.download_button(
            "Download report (HTML)",
            build_report(result, machine_info(), prediction, bundle),
            "performance_report.html", "text/html")
        st.download_button(
            "Download session results (CSV)",
            pd.DataFrame(history).to_csv(index=False),
            "session_results.csv", "text/csv")
    else:
        st.info("Run both modes on the Execution page to create a report.")

    if data is not None:
        st.download_button(
            "Download benchmark dataset (CSV)", data.to_csv(index=False),
            "performance_data.csv", "text/csv")


def main():
    st.set_page_config(page_title="Hashing Performance Analyzer", layout="wide")
    st.session_state.setdefault("history", [])
    pages = {
        "Dashboard": dashboard_page,
        "Hashing Module": hashing_page,
        "Serial and Parallel Execution": execution_page,
        "AI Analysis": ai_page,
        "Visualization": visualization_page,
        "Report": report_page,
    }
    choice = st.sidebar.radio("Pages", list(pages))
    pages[choice]()


if __name__ == "__main__":  # required for multiprocessing on Windows
    main()
