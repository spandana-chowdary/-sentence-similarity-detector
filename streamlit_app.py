import streamlit as st

from similarity import compare_sentences

st.set_page_config(page_title="Sentence Similarity Detector")
st.title("Sentence Similarity Detector")
st.caption("Understanding language through linear algebra and AI")

choice = st.radio("Comparison mode", ["Mathematical", "AI Semantic"], horizontal=True)
sentence1 = st.text_area("Sentence 1", "I love coding")
sentence2 = st.text_area("Sentence 2", "I love programming")

if st.button("Compare Sentences", type="primary"):
    mode = "mathematical" if choice == "Mathematical" else "ai"
    try:
        with st.spinner("Calculating..."):
            r = compare_sentences(sentence1.strip(), sentence2.strip(), mode)
    except Exception as error:
        st.error(str(error))
        st.stop()

    st.metric("Similarity score", f"{r['percentage']:.2f}%")
    st.progress(max(0.0, min(1.0, r["similarity"])))

    a, b, c = st.columns(3)
    a.metric("Dot product", f"{r['dot_product']:.4f}")
    b.metric("Magnitude A", f"{r['magnitude1']:.4f}")
    c.metric("Magnitude B", f"{r['magnitude2']:.4f}")

    st.subheader("Calculation")
    st.code(
        "Similarity = (A · B) / (||A|| × ||B||)\n"
        f"           = {r['dot_product']:.4f} / "
        f"({r['magnitude1']:.4f} × {r['magnitude2']:.4f})\n"
        f"           = {r['similarity']:.4f}"
    )

    st.subheader("Vectors")
    if mode == "mathematical":
        st.table({"Word": r["vocabulary"], "A": r["vector1"], "B": r["vector2"]})
        st.write("Shared words:", ", ".join(r["shared_words"]) or "None")
    else:
        st.write(f"{r['dimensions']} dimensions (first 12 shown)")
        st.table({"A": r["vector1"][:12], "B": r["vector2"][:12]})
