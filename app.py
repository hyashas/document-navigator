import sys
import pandas as pd
import streamlit as st

sys.path.append("src")
from answer import answer_question, get_index, MIN_SCORE, TOP_K, RETRIEVAL
from index import build_index

st.set_page_config(page_title="Document Navigator", page_icon="📄", layout="wide")
st.title("📄 Document Navigator")
st.caption("A transparent RAG assistant: every answer shows its citations and the evidence behind it.")


@st.cache_resource
def load():
    return get_index()


# ---------- Sidebar: settings ----------
with st.sidebar:
    st.header("Settings")
    method = st.radio("Retrieval method", ["vector", "hybrid"],
                      index=["vector", "hybrid"].index(RETRIEVAL),
                      help="vector = meaning only (FAISS). hybrid = meaning + keywords (BM25), combined with rank fusion.")
    k = st.slider("Top-k chunks to retrieve", 1, 10, TOP_K)
    min_score = st.slider("Minimum score (refuse below this)", 0.0, 1.0, MIN_SCORE, 0.05)
    if st.button("Rebuild index"):
        build_index()
        st.cache_resource.clear()
        st.success("Index rebuilt from data/pdfs")

index, chunks = load()
st.sidebar.write(f"Indexed chunks: **{len(chunks)}**")

# ---------- Question ----------
EXAMPLES = pd.read_csv("eval/eval_set.csv")["question"].tolist() + ["What is the capital of France?"]
question = st.selectbox("Ask a question about the documents", EXAMPLES, index=None,
                        accept_new_options=True,
                        placeholder="Type your own question, or pick an example from the list")

if question:
    with st.spinner("Retrieving and answering..."):
        result = answer_question(question, index, chunks, k=k, min_score=min_score, method=method)

    # Answer
    st.subheader("Answer")
    if result["refused"]:
        st.warning(result["answer"])
    else:
        st.success(result["answer"])

    # Citations + confidence
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Citations**")
        if result["citations"]:
            for c in result["citations"]:
                st.markdown(f"- `[{c}]`")
        else:
            st.write("None")
    with col2:
        score = result["top_score"]
        level = "High" if score >= 0.5 else "Medium" if score >= min_score else "Low"
        st.metric("Confidence (top similarity score)", f"{score:.3f}")
        st.caption(f"Confidence level: **{level}**")

    # Retrieval trace
    st.subheader(f"Retrieval trace ({method})")
    columns = ["rank", "chunk_id", "score", "bm25", "fused"] if method == "hybrid" else ["rank", "chunk_id", "score"]
    trace = pd.DataFrame(result["trace"])[columns]
    st.dataframe(trace, hide_index=True, width="stretch")
    if method == "hybrid":
        st.caption("score = cosine similarity · bm25 = keyword score · fused = rank-fusion score used for ordering")

    for r in result["trace"]:
        with st.expander(f"#{r['rank']}  {r['chunk_id']}  (score {r['score']})"):
            st.write(r["text"])
