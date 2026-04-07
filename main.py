"""
IMDB Sentiment Analysis — Streamlit Web App
============================================
Loads the trained Bidirectional SimpleRNN model (imdb_bidir_rnn_final.keras)
and predicts sentiment for any movie review entered by the user.

Run with:
    streamlit run main.py
"""

import os
import re
import numpy as np
import streamlit as st

# ── Page config (must be first Streamlit call) ───────────────
st.set_page_config(
    page_title="🎬 IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Suppress TF noise ────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ══════════════════════════════════════════════════════════════
#  Constants  (must match training configuration)
# ══════════════════════════════════════════════════════════════
VOCAB_SIZE = 10_000
MAX_LEN    = 300
MODEL_PATH = "Models/imdb_bidir_rnn_final.keras"

# ══════════════════════════════════════════════════════════════
#  Cached loaders
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading model weights…")
def load_model():
    """Load the saved Keras model from disk."""
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource(show_spinner="Building word index…")
def load_word_index():
    """Download (once) and return the IMDB word-to-index mapping."""
    raw = imdb.get_word_index()
    # IMDB reserves 0–3 for special tokens
    idx = {word: (i + 3) for word, i in raw.items()}
    idx.update({"<PAD>": 0, "<START>": 1, "<UNK>": 2, "<UNUSED>": 3})
    return idx


# ══════════════════════════════════════════════════════════════
#  Inference helpers
# ══════════════════════════════════════════════════════════════
def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, strip punctuation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def encode_review(text: str, word_index: dict) -> np.ndarray:
    """Convert raw review text → padded integer sequence."""
    text    = clean_text(text)
    tokens  = text.split()
    encoded = [word_index.get(tok, 2) for tok in tokens]        # 2 = <UNK>
    encoded = [t if t < VOCAB_SIZE else 2 for t in encoded]      # clip OOV
    return pad_sequences(
        [encoded], maxlen=MAX_LEN, padding="pre", truncating="pre"
    )


def predict(text: str, model, word_index: dict):
    """Return (probability_positive, label, confidence)."""
    seq  = encode_review(text, word_index)
    prob = float(model.predict(seq, verbose=0)[0][0])
    label = "POSITIVE" if prob >= 0.5 else "NEGATIVE"
    conf  = prob if prob >= 0.5 else 1.0 - prob
    return prob, label, conf


# ══════════════════════════════════════════════════════════════
#  Custom CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── General ── */
body { font-family: 'Segoe UI', sans-serif; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero h1 { color: #e94560; font-size: 2.4rem; margin: 0; }
.hero p  { color: #a8b2d8; font-size: 1.05rem; margin: 0.4rem 0 0; }

/* ── Result cards ── */
.result-positive {
    background: linear-gradient(135deg, #0d4f2e, #1a7a45);
    border: 1px solid #2ecc71;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(46,204,113,0.25);
}
.result-negative {
    background: linear-gradient(135deg, #4f0d0d, #7a1a1a);
    border: 1px solid #e74c3c;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(231,76,60,0.25);
}
.result-emoji  { font-size: 3.5rem; line-height: 1.2; }
.result-label  { font-size: 2rem; font-weight: 700; color: #fff; margin: 0.3rem 0; }
.result-conf   { font-size: 1rem; color: rgba(255,255,255,0.8); }

/* ── Confidence bar ── */
.conf-bar-wrap { background: #1e2a3a; border-radius: 999px;
                 height: 14px; overflow: hidden; margin: 0.6rem 0; }
.conf-bar-pos  { background: linear-gradient(90deg, #27ae60, #2ecc71);
                 height: 100%; border-radius: 999px; transition: width 0.5s ease; }
.conf-bar-neg  { background: linear-gradient(90deg, #c0392b, #e74c3c);
                 height: 100%; border-radius: 999px; transition: width 0.5s ease; }

/* ── Token stats ── */
.stat-box {
    background: #1e2a3a;
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #a8b2d8;
    font-size: 0.88rem;
}

/* ── Sample buttons ── */
div[data-testid="stButton"] > button {
    border-radius: 8px;
    font-size: 0.82rem;
    padding: 0.35rem 0.7rem;
    background: #1e2a3a;
    color: #a8b2d8;
    border: 1px solid #2a3a50;
    transition: all 0.2s;
}
div[data-testid="stButton"] > button:hover {
    background: #0f3460;
    color: #fff;
    border-color: #e94560;
}

/* ── Warning / info banners ── */
.warn-box {
    background: #2d1e00; border: 1px solid #f39c12;
    border-radius: 10px; padding: 1rem 1.2rem; color: #f8c471;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    threshold = st.slider(
        "Decision threshold",
        min_value=0.1, max_value=0.9,
        value=0.5, step=0.05,
        help="Probability above this value → POSITIVE"
    )

    st.markdown("---")
    st.markdown("### 🧠 Model Info")
    st.markdown("""
| Property | Value |
|----------|-------|
| Architecture | Bidirectional RNN |
| Vocab size | 10,000 |
| Max seq length | 300 |
| Embedding dim | 64 |
| RNN units | 128 → 64 |
    """)

    st.markdown("---")
    st.markdown("### 📁 Model File")
    model_exists = os.path.exists(MODEL_PATH)
    if model_exists:
        size_mb = os.path.getsize(MODEL_PATH) / 1e6
        st.success(f"✅ `{MODEL_PATH}`  ({size_mb:.1f} MB)")
    else:
        st.error(f"❌ `{MODEL_PATH}` not found")
        st.markdown("""
**To generate the model**, run the training notebook
`IMDB_SimpleRNN.ipynb` first. It saves the model as:
```
imdb_bidir_rnn_final.keras
```
Place that file in the same directory as `main.py`.
        """)

    st.markdown("---")
    st.caption("Built with TensorFlow + Streamlit")


# ══════════════════════════════════════════════════════════════
#  Hero banner
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>🎬 IMDB Sentiment Analyzer</h1>
  <p>Paste any movie review below — the trained RNN will tell you whether it's positive or negative.</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  Load model & word index
# ══════════════════════════════════════════════════════════════
model      = load_model()
word_index = load_word_index()

if model is None:
    st.markdown("""
<div class="warn-box">
⚠️ <strong>Model not found.</strong><br>
Run <code>IMDB_SimpleRNN.ipynb</code> to train and save
<code>imdb_bidir_rnn_final.keras</code>, then place it next to
<code>main.py</code> and restart the app.
</div>
""", unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════
#  Sample reviews
# ══════════════════════════════════════════════════════════════
SAMPLES = {
    "😊 Glowing review":
        "This movie was absolutely fantastic! The acting was superb and the "
        "cinematography was breathtaking. A masterpiece of modern cinema that "
        "I will remember for years. Highly recommended to everyone!",
    "😞 Harsh review":
        "Terrible film. Complete waste of time and money. The plot made no "
        "sense, the acting was wooden, and the ending was infuriating. "
        "I walked out halfway through and I never do that.",
    "😐 Mixed review":
        "An average movie with some good moments but nothing particularly "
        "memorable. The first half was slow and the second half slightly better. "
        "Worth watching once if you have nothing else to do.",
    "🤩 Enthusiastic review":
        "One of the best films I have seen in a decade. The director's vision "
        "is hauntingly beautiful, the performances are career-defining, and "
        "the score gave me chills throughout. A true cinematic experience.",
    "😤 Disappointed review":
        "I had such high hopes for this based on the trailers but it delivered "
        "nothing. Boring, predictable, full of clichés. The dialogue was "
        "cringe-worthy and the special effects looked cheap.",
}

st.markdown("#### 💡 Try a sample review")
cols = st.columns(len(SAMPLES))
for col, (label, text) in zip(cols, SAMPLES.items()):
    if col.button(label, use_container_width=True):
        st.session_state["review_text"] = text


# ══════════════════════════════════════════════════════════════
#  Text input
# ══════════════════════════════════════════════════════════════
st.markdown("#### ✏️ Or write your own")
review_text = st.text_area(
    label="Movie review",
    value=st.session_state.get("review_text", ""),
    height=160,
    placeholder="Type or paste a movie review here…",
    label_visibility="collapsed",
)

word_count = len(review_text.split()) if review_text.strip() else 0
token_info_col, btn_col = st.columns([3, 1])
token_info_col.markdown(
    f'<div class="stat-box">📝 Words: <strong>{word_count}</strong> &nbsp;|&nbsp; '
    f'Max sequence length: <strong>{MAX_LEN}</strong> &nbsp;|&nbsp; '
    f'Threshold: <strong>{threshold:.2f}</strong></div>',
    unsafe_allow_html=True
)
analyze_clicked = btn_col.button("🔍 Analyze", type="primary", use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  Prediction
# ══════════════════════════════════════════════════════════════
if analyze_clicked or st.session_state.get("review_text"):
    text_to_analyze = review_text.strip() or st.session_state.get("review_text", "")

    if not text_to_analyze:
        st.warning("Please enter a review before clicking Analyze.")
    else:
        with st.spinner("Running sentiment analysis…"):
            prob, _, conf = predict(text_to_analyze, model, word_index)

        # Apply custom threshold from sidebar
        is_positive = prob >= threshold
        label = "POSITIVE" if is_positive else "NEGATIVE"
        conf  = prob if is_positive else 1.0 - prob

        st.markdown("---")
        st.markdown("### 📊 Result")

        # ── Result card ───────────────────────────────────────
        if is_positive:
            st.markdown(f"""
<div class="result-positive">
  <div class="result-emoji">😊</div>
  <div class="result-label">POSITIVE</div>
  <div class="result-conf">Confidence: {conf*100:.1f}%</div>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="result-negative">
  <div class="result-emoji">😞</div>
  <div class="result-label">NEGATIVE</div>
  <div class="result-conf">Confidence: {conf*100:.1f}%</div>
</div>
""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Probability gauge ─────────────────────────────────
        st.markdown("**Sentiment probability spectrum**")
        bar_class = "conf-bar-pos" if is_positive else "conf-bar-neg"
        st.markdown(f"""
<div style="display:flex; justify-content:space-between; color:#a8b2d8; font-size:0.85rem; margin-bottom:4px;">
  <span>😞 Negative</span><span>😊 Positive</span>
</div>
<div class="conf-bar-wrap">
  <div class="{bar_class}" style="width:{prob*100:.1f}%;"></div>
</div>
<div style="text-align:center; color:#a8b2d8; font-size:0.85rem; margin-top:4px;">
  Raw positive probability: <strong>{prob:.4f}</strong> &nbsp;|&nbsp; Threshold: <strong>{threshold:.2f}</strong>
</div>
""", unsafe_allow_html=True)

        # ── Token breakdown ───────────────────────────────────
        with st.expander("🔬 Token & encoding details"):
            cleaned  = clean_text(text_to_analyze)
            tokens   = cleaned.split()
            encoded  = [word_index.get(t, 2) for t in tokens]
            encoded  = [t if t < VOCAB_SIZE else 2 for t in encoded]
            known    = sum(1 for t in tokens if word_index.get(t, 2) != 2 and word_index.get(t, 0) < VOCAB_SIZE)
            unknown  = len(tokens) - known
            truncated = max(0, len(tokens) - MAX_LEN)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total words",   len(tokens))
            c2.metric("Known tokens",  known)
            c3.metric("Unknown (UNK)", unknown)
            c4.metric("Truncated",     truncated)

            st.markdown("**First 20 token IDs fed to the model:**")
            seq = encode_review(text_to_analyze, word_index)
            st.code(str(seq[0, -20:].tolist()), language="python")

        # ── History (session) ─────────────────────────────────
        if "history" not in st.session_state:
            st.session_state["history"] = []

        st.session_state["history"].insert(0, {
            "review": text_to_analyze[:80] + ("…" if len(text_to_analyze) > 80 else ""),
            "label":  label,
            "prob":   prob,
            "conf":   conf,
        })
        st.session_state["history"] = st.session_state["history"][:10]  # keep last 10


# ══════════════════════════════════════════════════════════════
#  Prediction history
# ══════════════════════════════════════════════════════════════
if st.session_state.get("history"):
    st.markdown("---")
    st.markdown("### 🕓 Session History")

    header_cols = st.columns([4, 1, 1, 1])
    header_cols[0].markdown("**Review preview**")
    header_cols[1].markdown("**Sentiment**")
    header_cols[2].markdown("**Probability**")
    header_cols[3].markdown("**Confidence**")

    for entry in st.session_state["history"]:
        row = st.columns([4, 1, 1, 1])
        row[0].markdown(f"<small>{entry['review']}</small>", unsafe_allow_html=True)
        color = "#2ecc71" if entry["label"] == "POSITIVE" else "#e74c3c"
        row[1].markdown(
            f"<span style='color:{color}; font-weight:bold;'>{entry['label']}</span>",
            unsafe_allow_html=True
        )
        row[2].markdown(f"`{entry['prob']:.3f}`")
        row[3].markdown(f"`{entry['conf']*100:.1f}%`")

    if st.button("🗑️ Clear history"):
        st.session_state["history"] = []
        st.rerun()