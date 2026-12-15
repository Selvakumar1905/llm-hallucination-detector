import streamlit as st
from src.pipeline import check_answer
from src.retriever import chunks

st.set_page_config(page_title="LLM Hallucination Detector", page_icon="🔍")

st.title("🔍 LLM Hallucination Detector")
st.write("Paste an AI-generated answer. Each claim is checked against your trusted documents.")

# ---------- Example answers (handy for demo) ----------
EXAMPLES = {
    "Pick an example...": "",
    "Correct answer": "Python was created by Guido van Rossum. Python was first released in 1991.",
    "Wrong facts": "Python was created by James Gosling. Python was first released in 1985.",
    "Mixed answer": "Python was first released in 1991. Python is mainly used for building mobile games.",
}

def load_example():
    st.session_state["answer_text"] = EXAMPLES[st.session_state["example"]]

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write(f"📚 Chunks loaded: **{len(chunks)}**")
    st.markdown(
        "**How it works**\n"
        "1. Split the answer into claims\n"
        "2. Find matching text in trusted docs\n"
        "3. Check each claim with an NLI model\n"
        "4. Give a trust score"
    )
    st.markdown("🟢 Supported  \n🟡 Not found  \n🔴 Contradicted")

# ---------- Input ----------
st.selectbox("Try an example", list(EXAMPLES.keys()), key="example", on_change=load_example)
answer = st.text_area("AI answer to check", key="answer_text", height=150)

# ---------- Run ----------
if st.button("Check", type="primary"):
    if not answer.strip():
        st.warning("Please paste an answer first.")
    else:
        with st.spinner("Checking claims..."):
            results, trust = check_answer(answer)

        st.subheader("Result")
        st.metric("Trust score", f"{trust * 100:.0f}%")
        st.progress(trust)

        if trust >= 0.8:
            st.success("Looks reliable: most claims are backed by the documents.")
        elif trust >= 0.4:
            st.warning("Partly reliable: some claims could not be verified.")
        else:
            st.error("Likely hallucination: most claims are not backed by the documents.")

        st.subheader("Claim by claim")
        for r in results:
            label = r["label"]
            if label == "supported":
                st.success(f"✅ **Supported**: {r['claim']}")
            elif label == "contradicted":
                st.error(f"❌ **Contradicted**: {r['claim']}")
            else:
                st.warning(f"⚠️ **Not found in documents**: {r['claim']}")

            if r["evidence"]:
                with st.expander(f"Evidence (confidence {r['score']:.2f}, source: {r['evidence']['source']})"):
                    st.write(r["evidence"]["text"])