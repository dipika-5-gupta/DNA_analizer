"""
DNA Sequence Analyzer
----------------------
A Streamlit web app that lets researchers upload a .txt dataset of DNA
sequences, search for genetic patterns, compare sequences, and view
visual similarity reports.

Run with:  streamlit run app.py
"""

import io
import re
import itertools
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="DNA Sequence Analyzer", layout="wide")

# ----------------------------------------------------------------------
# 1. PARSING THE DATASET
# ----------------------------------------------------------------------
def parse_dataset(raw_text: str) -> dict:
    """
    Accepts two common formats and returns {sequence_id: sequence_string}

    FASTA style:
        >Sample1
        ATGCGTAA...
    Plain style:
        Sample1: ATGCGTAA...
        Sample2, ATGCGTAA...
    """
    sequences = {}
    raw_text = raw_text.strip()

    if ">" in raw_text:  # FASTA-like
        blocks = raw_text.split(">")
        for block in blocks:
            if not block.strip():
                continue
            lines = block.strip().splitlines()
            name = lines[0].strip()
            seq = "".join(l.strip() for l in lines[1:])
            seq = re.sub(r"[^ACGTUacgtu]", "", seq).upper()
            if seq:
                sequences[name] = seq
    else:  # plain "ID: SEQUENCE" or "ID, SEQUENCE" or just raw lines
        for i, line in enumerate(raw_text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                name, seq = line.split(":", 1)
            elif "," in line:
                name, seq = line.split(",", 1)
            else:
                name, seq = f"Sequence_{i}", line
            seq = re.sub(r"[^ACGTUacgtu]", "", seq).upper()
            if seq:
                sequences[name.strip()] = seq

    return sequences


# ----------------------------------------------------------------------
# 2. EFFICIENT PATTERN SEARCH — KMP ALGORITHM (O(n + m))
# ----------------------------------------------------------------------
def _build_lps(pattern: str):
    """Longest Prefix Suffix table used by KMP."""
    lps = [0] * len(pattern)
    length = 0
    i = 1
    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length != 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1
    return lps


def kmp_search(text: str, pattern: str):
    """Returns a list of 0-indexed positions where pattern occurs in text."""
    if not pattern:
        return []
    lps = _build_lps(pattern)
    positions = []
    i = j = 0
    while i < len(text):
        if text[i] == pattern[j]:
            i += 1
            j += 1
            if j == len(pattern):
                positions.append(i - j)
                j = lps[j - 1]
        elif j != 0:
            j = lps[j - 1]
        else:
            i += 1
    return positions


# ----------------------------------------------------------------------
# 3. SEQUENCE SIMILARITY (k-mer based, fast and dependency-free)
# ----------------------------------------------------------------------
def kmer_set(seq: str, k: int = 4):
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def similarity(seq1: str, seq2: str, k: int = 4) -> float:
    """Jaccard similarity of k-mer sets, returned as a percentage."""
    a, b = kmer_set(seq1, k), kmer_set(seq2, k)
    if not a or not b:
        return 0.0
    return 100 * len(a & b) / len(a | b)


# ----------------------------------------------------------------------
# 4. STREAMLIT UI
# ----------------------------------------------------------------------
st.title("🧬 DNA Sequence Analyzer")
st.caption("Upload a dataset, search patterns, compare sequences, and view visual reports.")

uploaded_file = st.file_uploader("Upload a .txt dataset of DNA sequences", type=["txt"])

if "sequences" not in st.session_state:
    st.session_state.sequences = {}

if uploaded_file is not None:
    text = uploaded_file.read().decode("utf-8", errors="ignore")
    st.session_state.sequences = parse_dataset(text)

sequences = st.session_state.sequences

if not sequences:
    st.info("No dataset loaded yet. Upload a .txt file to begin, "
             "or try the sample format below.")
    with st.expander("See accepted file format examples"):
        st.code(">Sample1\nATGCGTAACCGGTA\n>Sample2\nATGCGTTACCGGTC", language="text")
else:
    st.success(f"Loaded {len(sequences)} sequences: " + ", ".join(list(sequences.keys())[:10]) +
               (" ..." if len(sequences) > 10 else ""))

    tab1, tab2, tab3 = st.tabs(["🔍 Pattern Search", "🔬 Compare Sequences", "📊 Similarity Report"])

    # ---------------- TAB 1: PATTERN SEARCH ----------------
    with tab1:
        pattern = st.text_input("Enter a DNA pattern to search for (e.g. ATG)").upper().strip()
        pattern = re.sub(r"[^ACGTU]", "", pattern)

        if pattern:
            results = []
            for name, seq in sequences.items():
                positions = kmp_search(seq, pattern)
                results.append({
                    "Sequence": name,
                    "Occurrences": len(positions),
                    "Positions": ", ".join(map(str, positions[:20])) + (" ..." if len(positions) > 20 else "")
                })
            df = pd.DataFrame(results).sort_values("Occurrences", ascending=False)
            st.dataframe(df, use_container_width=True)

            fig = px.bar(df, x="Sequence", y="Occurrences",
                         title=f"Occurrences of pattern '{pattern}' per sequence",
                         color="Occurrences", color_continuous_scale="Viridis")
            st.plotly_chart(fig, use_container_width=True)

    # ---------------- TAB 2: COMPARE TWO SEQUENCES ----------------
    with tab2:
        names = list(sequences.keys())
        col1, col2 = st.columns(2)
        seq_a_name = col1.selectbox("Sequence A", names, index=0)
        seq_b_name = col2.selectbox("Sequence B", names, index=min(1, len(names) - 1))

        seq_a, seq_b = sequences[seq_a_name], sequences[seq_b_name]
        sim = similarity(seq_a, seq_b)

        st.metric("Similarity score (k-mer based)", f"{sim:.1f}%")

        min_len = min(len(seq_a), len(seq_b))
        matches = sum(1 for i in range(min_len) if seq_a[i] == seq_b[i])
        st.write(f"Direct position-by-position identity over the first {min_len} bases: "
                 f"**{matches}/{min_len} ({100*matches/min_len:.1f}%)**")

        # simple visual alignment strip (first 200 bases)
        window = 200
        a_disp, b_disp = seq_a[:window], seq_b[:window]
        match_line = "".join("|" if i < len(a_disp) and i < len(b_disp) and a_disp[i] == b_disp[i]
                              else " " for i in range(max(len(a_disp), len(b_disp))))
        st.text(f"{seq_a_name[:15]:<15} {a_disp}")
        st.text(f"{'match':<15} {match_line}")
        st.text(f"{seq_b_name[:15]:<15} {b_disp}")
        if window < max(len(seq_a), len(seq_b)):
            st.caption(f"Showing first {window} bases only.")

    # ---------------- TAB 3: SIMILARITY HEATMAP ----------------
    with tab3:
        names = list(sequences.keys())
        if len(names) < 2:
            st.warning("Need at least 2 sequences for a similarity report.")
        else:
            matrix = pd.DataFrame(index=names, columns=names, dtype=float)
            for a, b in itertools.product(names, names):
                matrix.loc[a, b] = similarity(sequences[a], sequences[b])

            fig = go.Figure(data=go.Heatmap(
                z=matrix.values, x=names, y=names,
                colorscale="RdYlGn", zmin=0, zmax=100,
                colorbar=dict(title="% similarity")
            ))
            fig.update_layout(title="Pairwise sequence similarity", height=500)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(matrix.round(1), use_container_width=True)