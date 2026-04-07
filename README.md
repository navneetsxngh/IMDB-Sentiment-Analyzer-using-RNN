# 🎬 IMDB Sentiment Analyzer using RNN

> A Bidirectional SimpleRNN model trained on the IMDB movie review dataset for binary sentiment classification, with a Streamlit web app for real-time predictions.

---

## 📌 Overview

This project builds an end-to-end NLP pipeline that classifies movie reviews as **Positive** or **Negative** using a stacked Bidirectional SimpleRNN. The trained model is served through an interactive Streamlit web application where users can type any review and get an instant sentiment prediction with a confidence score.

---

## 📁 Repository Structure

```
IMDB-Sentiment-Analyzer-using-RNN/
│
├── Images/                   # Screenshots and result plots
├── Models/                   # Saved Keras model weights (.keras)
│
├── IMDB_SimpleRNN.ipynb      # Main training notebook (full pipeline)
├── simpleRNN.ipynb           # Baseline SimpleRNN experiments
├── predictions.ipynb         # Inference & evaluation notebook
├── Embeddings.ipynb          # Word embedding exploration
├── Word Embedding.ipynb      # Embedding visualizations
│
├── main.py                   # Streamlit web application
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

---

## 🧠 Model Architecture

```
Input (300 tokens)
        │
  Embedding Layer         → vocab: 10,000 | dim: 64
        │
  Bidirectional SimpleRNN → 128 units | return_sequences=True
        │  Dropout(0.3)
  Bidirectional SimpleRNN → 64 units
        │  Dropout(0.3)
  Dense(64, ReLU) → BatchNormalization → Dropout(0.2)
        │
  Dense(1, Sigmoid)       → P(positive)
```

**Key design choices:**
- **Bidirectional RNN** — reads sequences forward and backward, doubling context
- **Pre-padding & pre-truncation** — preserves the ending of long reviews (most sentiment-bearing)
- **Gradient clipping** (`clipnorm=1.0`) — stabilizes recurrent training
- **L2 regularization** on embedding and recurrent weights — reduces overfitting
- **EarlyStopping + ReduceLROnPlateau** — smart training with automatic LR decay

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | `tensorflow.keras.datasets.imdb` |
| Total reviews | 50,000 |
| Train / Test split | 25,000 / 25,000 |
| Class balance | 50% positive, 50% negative |
| Vocabulary size | 10,000 (top frequent words) |
| Max sequence length | 300 tokens |

---

## ⚙️ Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/navneetsxngh/IMDB-Sentiment-Analyzer-using-RNN.git
cd IMDB-Sentiment-Analyzer-using-RNN
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Train the model**

Open and run `IMDB_SimpleRNN.ipynb` end-to-end. It will save the trained model to the `Models/` directory as `imdb_bidir_rnn_final.keras`.

**4. Launch the web app**
```bash
streamlit run main.py
```

---

## 🌐 Web App Features

- 📝 **Text input** — paste or type any movie review
- 💡 **Sample reviews** — one-click demo with pre-written positive/negative/mixed examples
- 📊 **Probability bar** — visual spectrum from negative to positive
- 🎚️ **Adjustable threshold** — tune the decision boundary via sidebar slider
- 🔬 **Token details** — see word count, unknown tokens, and the encoded sequence
- 🕓 **Session history** — tracks your last 10 predictions in a table

---

## 📓 Notebooks

| Notebook | Description |
|----------|-------------|
| `IMDB_SimpleRNN.ipynb` | Full pipeline: EDA → preprocessing → model training → evaluation → inference |
| `simpleRNN.ipynb` | Baseline experiments with a vanilla SimpleRNN |
| `predictions.ipynb` | Load saved model and run predictions |
| `Embeddings.ipynb` | Explore and experiment with word embeddings |
| `Word Embedding.ipynb` | Visualize learned embedding space |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-red?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">Made by <a href="https://github.com/navneetsxngh">navneetsxngh</a></p>