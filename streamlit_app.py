from html import escape

import streamlit as st

from similarity import compare_sentences

st.set_page_config(page_title="Sentence Similarity Detector", page_icon="🔮", layout="wide")

st.markdown("""<style>
.stApp {background: radial-gradient(circle at top left,#2a1650,#0D0B17 55%); color:#F8FAFC}
header[data-testid="stHeader"] {background:transparent}
.stApp h1,.stApp h3,.stApp p,.stApp label,.stApp li {color:#F8FAFC}
.hero {padding:28px;border-radius:22px;background:linear-gradient(120deg,#7C3AED,#DB2777,#0D9488);margin-bottom:18px}
.hero h1 {margin:0;padding:0}
.card {background:#151124;border:1px solid #352750;border-radius:18px;padding:18px;text-align:center;margin-bottom:12px;height:100%}
.num {font-size:30px;font-weight:700}
.chip {display:inline-block;padding:5px 14px;margin:4px;border-radius:20px;color:#0D0B17;font-weight:600}
.stTextArea textarea {background:#211A36;color:#F8FAFC;-webkit-text-fill-color:#F8FAFC}
.stButton button {width:100%;border:0;border-radius:12px;background:linear-gradient(90deg,#8B5CF6,#EC4899)}
.stButton button p {color:white;font-weight:700}
</style>""", unsafe_allow_html=True)

EXAMPLES = [
    ("I love coding", "I love programming"),
    ("I love coding", "I hate coding"),
    ("Artificial intelligence is amazing", "AI is fascinating"),
    ("Python is easy to learn", "Learning Python is simple"),
    ("The cat sleeps on the sofa", "The dog rests on the couch"),
    ("I enjoy playing cricket", "The weather is beautiful today"),
]

state = st.session_state
state.setdefault("s1", EXAMPLES[0][0])
state.setdefault("s2", EXAMPLES[0][1])
state.setdefault("example", 1)


def load_example():
    state.s1, state.s2 = EXAMPLES[state.example % len(EXAMPLES)]
    state.example += 1


def clear():
    state.s1 = state.s2 = ""


def card(column, value, title, color):
    column.markdown(
        f"<div class='card'><div class='num' style='color:{color}'>{value}</div>{title}</div>",
        unsafe_allow_html=True)


def chips(title, words, color):
    items = "".join(f"<span class='chip' style='background:{color}'>{escape(w)}</span>" for w in words)
    st.markdown(f"**{title}**<br>{items or 'None'}", unsafe_allow_html=True)


st.markdown("<div class='hero'><h1>🔮 Sentence Similarity Detector</h1>"
            "Understanding language through Linear Algebra & AI<br>"
            "<b>NLP × LINEAR ALGEBRA × AI</b></div>", unsafe_allow_html=True)

choice = st.radio("Comparison mode", ["Mathematical", "AI Semantic"], horizontal=True)
mode = "mathematical" if choice == "Mathematical" else "ai"
st.caption("Binary Bag of Words • Word overlap • Dot Product • Cosine Similarity"
           if mode == "mathematical" else
           "AI Sentence Embeddings • Contextual meaning • Dot Product • Cosine Similarity")

for column, key, label in zip(st.columns(2), ["s1", "s2"], ["🟣 Sentence 01", "🩷 Sentence 02"]):
    with column:
        st.text_area(label, key=key)
        st.caption(f"{len(state[key].split())} words • {len(state[key])} characters")

b1, b2, b3 = st.columns(3)
run = b1.button("✨ Compare Sentences")
b2.button("🎲 Try Example", on_click=load_example)
b3.button("🧹 Clear", on_click=clear)

if run:
    try:
        with st.spinner("Calculating..."):
            r = compare_sentences(state.s1.strip(), state.s2.strip(), mode)
    except Exception as error:
        st.error(str(error))
        st.stop()

    p = r["percentage"]
    if p >= 80:
        level, color = "High", "#4ADE80"
    elif p >= 50:
        level, color = "Moderate", "#FBBF24"
    else:
        level, color = "Low", "#FB7185"
    kind = "Lexical" if mode == "mathematical" else "Semantic"

    st.markdown(
        f"<div class='card'><div class='num' style='font-size:60px;color:{color}'>{p:.2f}%</div>"
        f"<h3 style='color:{color}'>{level} {kind} Similarity</h3>"
        f"<div style='background:#211A36;border-radius:12px'><div style='width:{max(0, min(100, p))}%;"
        f"height:16px;border-radius:12px;background:{color}'></div></div></div>",
        unsafe_allow_html=True)

    cols = st.columns(5)
    card(cols[0], f"{r['dot_product']:.4f}", "Dot Product", "#5EEAD4")
    card(cols[1], f"{r['magnitude1']:.4f}", "Magnitude A", "#A78BFA")
    card(cols[2], f"{r['magnitude2']:.4f}", "Magnitude B", "#F472B6")
    card(cols[3], len(r["shared_words"]) if "shared_words" in r else "N/A", "Shared Words", "#4ADE80")
    card(cols[4], r["dimensions"], "Vector Dimensions", "#FBBF24")

    st.subheader("🔤 Word Overlap Analysis")
    if mode == "mathematical":
        chips("Shared words", r["shared_words"], "#4ADE80")
        chips("Only in sentence 1", r["only_sentence1"], "#A78BFA")
        chips("Only in sentence 2", r["only_sentence2"], "#F472B6")
    else:
        st.info("AI mode compares the meaning of whole sentences, so word overlap is not used in the score.")

    st.subheader("📊 Vector Analysis")
    if mode == "mathematical":
        st.write("Tokens A:", r["words1"])
        st.write("Tokens B:", r["words2"])
        st.dataframe({"Word": r["vocabulary"], "A": r["vector1"], "B": r["vector2"]}, hide_index=True)
    else:
        st.write(f"Model: {r['model']}. First 12 of {r['dimensions']} dimensions; all are used.")
        st.bar_chart({"A": r["vector1"][:12], "B": r["vector2"][:12]},
                     color=["#A78BFA", "#F472B6"], stack=False)

    st.subheader("🧮 Formula and Calculation")
    st.code(
        "Cosine Similarity = (A · B) / (||A|| × ||B||)\n\n"
        f"Step 1: A · B = sum of (Ai × Bi) = {r['dot_product']:.6f}\n"
        f"Step 2: ||A|| = √(a1² + ... + an²) = {r['magnitude1']:.6f}\n"
        f"        ||B|| = √(b1² + ... + bn²) = {r['magnitude2']:.6f}\n"
        f"Step 3: {r['dot_product']:.6f} / ({r['magnitude1']:.6f} × {r['magnitude2']:.6f})"
        f" = {r['similarity']:.6f}\n"
        f"Step 4: {r['similarity']:.6f} × 100 = {p:.2f}%", language=None)

st.subheader("⚙️ How It Works")
steps = ["Accept two sentences", "Preprocess input text", "Select representation method",
         "Generate sentence vectors", "Calculate dot product", "Calculate vector magnitudes",
         "Apply cosine similarity", "Display similarity percentage"]
for row in (0, 4):
    for i, column in enumerate(st.columns(4), start=row):
        card(column, f"{i + 1:02}", steps[i], "#A78BFA")

st.subheader("📘 About This Project")
left, right = st.columns(2)
left.markdown("""**Mathematical mode**
- Uses Binary Bag of Words: 1 for a word that is present, 0 if absent.
- The dot product counts common unique words.
- Cosine similarity normalizes the overlap.

**Limitations**
- Does not understand synonyms, word order or context.
- Does not reliably understand negation.""")
right.markdown("""**AI Semantic mode**
- Uses pretrained sentence embeddings (dense vectors).
- Uses the same cosine formula.
- Recognizes many synonyms and paraphrases.
- May still make mistakes with context or negation.

The score is not a probability or a guarantee of accuracy.""")
