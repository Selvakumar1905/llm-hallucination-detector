import sys
import html
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import streamlit as st
from nltk.tokenize import sent_tokenize

st.set_page_config(page_title="LLM Hallucination Detector", page_icon="🔍", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.card {padding: 12px 16px; border-radius: 10px; background: rgba(128,128,128,0.10); margin: 12px 0 4px 0;}
.tag {font-weight: 700; font-size: 0.85rem; letter-spacing: 0.03em; text-transform: uppercase;}
.claim {font-size: 1.05rem; margin-top: 4px;}
.hero {font-size: 2.2rem; font-weight: 800; margin-bottom: 0;}
.sub {opacity: 0.7; margin-bottom: 1.2rem;}
</style>
""", unsafe_allow_html=True)

STYLE = {
    "supported":    ("#16a34a", "✅", "Supported"),
    "contradicted": ("#dc2626", "❌", "Contradicted"),
    "not found":    ("#d97706", "⚠️", "Not found in source"),
}


@st.cache_resource(show_spinner="Loading models... (first time takes a while)")
def load_models():
    from src import engine
    from src.verifier import verify
    engine.get_embedder()
    return engine, verify


@st.cache_resource(show_spinner="Reading and indexing the source document...")
def build_kb(docs, size):
    engine, _ = load_models()
    return engine.build_index(list(docs), size)


try:
    engine, verify = load_models()
except Exception as e:
    st.error("Could not load the detector:")
    st.code(f"{type(e).__name__}: {e}")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    chunk_size = st.slider("Chunk size (sentences)", 1, 6, 3)
    k = st.slider("Evidence chunks per claim (k)", 1, 5, 3)
    st.divider()
    st.markdown("**Legend**  \n✅ Supported  \n⚠️ Not found  \n❌ Contradicted")

st.markdown('<p class="hero">🔍 LLM Hallucination Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Upload a trusted source, paste the AI output, and see which claims are backed up.</p>',
            unsafe_allow_html=True)

# ---------- Step 1: Source ----------
st.subheader("1️⃣ Trusted source document")
tab_up, tab_paste = st.tabs(["Upload file(s)", "Paste text"])

docs = []
with tab_up:
    files = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"],
                             accept_multiple_files=True)
    for f in files or []:
        try:
            text = engine.read_file(f)
            if text.strip():
                docs.append((f.name, text))
            else:
                st.warning(f"No readable text in {f.name} (scanned PDF?).")
        except Exception as e:
            st.error(f"Could not read {f.name}: {e}")

with tab_paste:
    pasted = st.text_area("Paste source text", height=150, key="source_text")
    if pasted.strip():
        docs.append(("pasted_text", pasted))

if docs:
    st.success(f"Source ready: {len(docs)} document(s) loaded.")

# ---------- Step 2: AI output ----------
st.subheader("2️⃣ AI-generated output")
answer = st.text_area("Paste the AI answer to check", height=140,
                      placeholder="Paste the AI-generated answer here...")

# ---------- Step 3: Check ----------
st.subheader("3️⃣ Check")
if st.button("🔎 Check for hallucinations", type="primary"):
    if not docs:
        st.warning("Please upload or paste a source document first.")
    elif not answer.strip():
        st.warning("Please paste the AI answer.")
    else:
        try:
            index, chunks = build_kb(tuple(docs), chunk_size)
        except Exception as e:
            st.error(str(e))
            st.stop()

        with st.spinner("Checking claims..."):
            results = []
            for claim in sent_tokenize(answer):
                claim = claim.strip()
                if len(claim) < 3:
                    continue
                ev = engine.retrieve(index, chunks, claim, k)
                results.append({"claim": claim, **verify(claim, ev)})

        n_sup = sum(r["label"] == "supported" for r in results)
        n_nf = sum(r["label"] == "not found" for r in results)
        n_con = sum(r["label"] == "contradicted" for r in results)
        trust = n_sup / max(len(results), 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trust score", f"{trust * 100:.0f}%")
        m2.metric("✅ Supported", n_sup)
        m3.metric("⚠️ Not found", n_nf)
        m4.metric("❌ Contradicted", n_con)
        st.progress(float(trust))

        if n_con > 0:
            st.error("Some claims contradict the source. Likely hallucination.")
        elif trust >= 0.7:
            st.success("Looks reliable: claims are backed by the source.")
        else:
            st.warning("Many claims could not be verified in the source.")

        st.subheader("Claim by claim")
        for r in results:
            color, icon, name = STYLE[r["label"]]
            st.markdown(
                f'<div class="card" style="border-left:6px solid {color}">'
                f'<div class="tag" style="color:{color}">{icon} {name}</div>'
                f'<div class="claim">{html.escape(r["claim"])}</div></div>',
                unsafe_allow_html=True,
            )
            if r["evidence"]:
                with st.expander(f"Evidence · {r['evidence']['source']} · confidence {r['score']:.2f}"):
                    st.write(r["evidence"]["text"])
            else:
                st.caption("No matching evidence in the source.")