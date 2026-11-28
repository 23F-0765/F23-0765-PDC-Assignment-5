"""PDC Assignment 4 - Streamlit app: Q1 + Q2 (run the MPI C programs live) and Q3 (performance dashboard)."""
import json
import os
import shutil
import subprocess
import tempfile

import pandas as pd
import streamlit as st

st.set_page_config(page_title="PDC Assignment 5", layout="wide")

# key: (c file, title, what it does, allowed process counts, default p, needs a/b range, sort output lines?)
PROGRAMS = {
    "1A": ("1A_message_chain.c", "1A - Point-to-point message chain",
           "P0 sends 42 -> P1 doubles it -> P2 adds 10 -> P3 prints the final value (needs exactly 4 processes).", [4], 4, False, False),
    "1B1": ("1B_ring_blocking.c", "1B (version 1) - Ring with blocking Send/Recv",
            "Each process sends its rank to the next one in the ring. Even ranks send first, odd ranks receive first.", [2, 3, 4, 5, 6, 8], 4, False, True),
    "1B2": ("1B_ring_nonblocking.c", "1B (version 2) - Ring with non-blocking Isend/Irecv",
            "Same ring using MPI_Isend / MPI_Irecv / MPI_Waitall. Output matches version 1.", [2, 3, 4, 5, 6, 8], 4, False, True),
    "1C": ("1C_all_to_all.c", "1C - All-to-all exchange with Send/Recv only",
           "Every process sends one value to every other process; the program verifies recv_buf[i] == i*10 + rank.", [2, 3, 4, 5, 6], 3, False, True),
    "2A": ("2A_array_sum.c", "2A - Parallel array sum (Scatter + Reduce)",
           "Sums 1..1,000,000 across processes, checks N(N+1)/2 and prints the elapsed time.", [1, 2, 4, 5, 8], 4, False, False),
    "2B": ("2B_prime_counter.c", "2B - Prime counter (Bcast + Gather)",
           "Counts primes in [a, b] by splitting the range over the processes.", [1, 2, 3, 4, 6, 8], 4, True, False),
    "2C": ("2C_matrix_vector.c", "2C - Matrix-vector multiplication (Bcast + Scatter + Gather)",
           "8x8 matrix A[i][j] = i + j times x[i] = i + 1, checked against a serial result.", [1, 2, 4, 8], 4, False, False),
}
SAMPLES = json.load(open("sample_outputs.json")) if os.path.exists("sample_outputs.json") else {}


@st.cache_resource
def compile_program(c_file):
    """Compile a C file once with mpicc and return the path of the executable."""
    out_dir = tempfile.mkdtemp()
    exe = os.path.join(out_dir, c_file.replace(".c", ""))
    res = subprocess.run(["mpicc", "-O2", "-o", exe, os.path.join("mpi_programs", c_file)],
                         capture_output=True, text=True)
    return (exe, "") if res.returncode == 0 else (None, res.stderr)


def run_mpi(c_file, p, args, sort_lines):
    exe, err = compile_program(c_file)
    if exe is None:
        return "Compile error:\n" + err
    cmd = ["mpirun", "-np", str(p), "--oversubscribe"]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.append("--allow-run-as-root")
    env = dict(os.environ, OMPI_MCA_btl_vader_single_copy_mechanism="none")
    try:
        res = subprocess.run(cmd + [exe] + args, capture_output=True, text=True, timeout=30, env=env)
    except subprocess.TimeoutExpired:
        return "Timed out after 30 s"
    text = res.stdout
    if sort_lines:                                    # processes print in random order, so sort for readability
        text = "\n".join(sorted(text.strip().splitlines())) + "\n"
    return text + (res.stderr if res.returncode != 0 else "")


def show_program(key):
    c_file, title, desc, p_options, p_default, needs_range, sort_lines = PROGRAMS[key]
    st.subheader(title)
    st.write(desc)
    with st.expander("Show C source code"):
        st.code(open(os.path.join("mpi_programs", c_file)).read(), language="c")

    cols = st.columns(3)
    p = cols[0].selectbox("Number of processes (p)", p_options, index=p_options.index(p_default), key=f"p_{key}")
    args = []
    if needs_range:
        a = cols[1].number_input("a (start)", 0, 2_000_000, 2, key=f"a_{key}")
        b = cols[2].number_input("b (end)", 1, 2_000_000, 100_000, key=f"b_{key}")
        args = [str(int(a)), str(int(b))]

    if st.button("Compile & run", key=f"run_{key}"):
        if shutil.which("mpicc") and shutil.which("mpirun"):
            with st.spinner("Running..."):
                st.code(run_mpi(c_file, p, args, sort_lines), language="text")
        else:
            st.info("MPI is not installed on this server, so here is a recorded sample run instead.")
            st.code(SAMPLES.get(key, "No sample available."), language="text")
    st.divider()


def show_q3():
    st.header("Q3 - Parallel Performance Analyzer (Monte-Carlo pi)")
    if not os.path.exists("results/metrics.csv"):
        st.warning("Copy the `results/` and `figures/` folders produced by main.ipynb next to this app.")
        return
    df = pd.read_csv("results/metrics.csv")
    st.dataframe(df, width="stretch")

    metric = st.selectbox("Metric to plot", ["S", "E", "T_P", "C", "T_o", "f"], index=0)
    chart = df.pivot(index="p", columns="n", values=metric)
    chart.columns = [f"n = {n:.0e}" for n in chart.columns]
    st.line_chart(chart)

    st.subheader("Problem size needed for E >= 0.6")
    for p in sorted(df[df.p > 1].p.unique()):
        ok = df[(df.p == p) & (df.E >= 0.6)]
        st.write(f"p = {p}: " + (f"n = {int(ok.n.min()):.0e}" if len(ok) else "not reached for any tested n"))

    st.subheader("Figures")
    for name in ["dashboard", "time_vs_p", "speedup_vs_p", "efficiency_vs_p", "overhead_vs_p"]:
        path = f"figures/{name}.png"
        if os.path.exists(path):
            st.image(path, width="stretch")


st.title("PDC Assignment 4 - Message-Passing Paradigm")
tab1, tab2, tab3 = st.tabs(["Q1 - Ring & Deadlock", "Q2 - Collectives", "Q3 - Performance Analyzer"])
with tab1:
    st.header("Q1 - Ring Communication & Deadlock-Safe MPI")
    for k in ["1A", "1B1", "1B2", "1C"]:
        show_program(k)
with tab2:
    st.header("Q2 - MPI Collective Operations")
    for k in ["2A", "2B", "2C"]:
        show_program(k)
with tab3:
    show_q3()
