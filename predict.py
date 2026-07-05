"""
predict.py
----------
Carrega os artefatos treinados (TF-IDF e Word2Vec) e expõe uma função
única de predição, usada tanto via CLI quanto pelo app Streamlit.
"""

import os

import joblib
import numpy as np
from gensim.models import Word2Vec

from features import document_vector
from preprocessing import preprocess, preprocess_to_string

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

_cache = {}


def _load_artifacts():
    if not _cache:
        _cache["tfidf"] = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
        _cache["clf_tfidf"] = joblib.load(os.path.join(MODELS_DIR, "clf_tfidf.joblib"))
        _cache["w2v"] = Word2Vec.load(os.path.join(MODELS_DIR, "word2vec.model"))
        _cache["clf_w2v"] = joblib.load(os.path.join(MODELS_DIR, "clf_word2vec.joblib"))
    return _cache


def predict_sentiment(text: str, method: str = "tfidf"):
    """Retorna (label, confidence, tokens_processados) para o texto dado.

    method: 'tfidf' ou 'word2vec'
    label: 'positivo' ou 'negativo'
    confidence: probabilidade do modelo para a classe prevista (0-1)
    """
    artifacts = _load_artifacts()
    tokens = preprocess(text)

    if method == "tfidf":
        vec = artifacts["tfidf"].transform([" ".join(tokens)])
        proba = artifacts["clf_tfidf"].predict_proba(vec)[0]
    elif method == "word2vec":
        vec = document_vector(artifacts["w2v"], tokens).reshape(1, -1)
        proba = artifacts["clf_w2v"].predict_proba(vec)[0]
    else:
        raise ValueError("method deve ser 'tfidf' ou 'word2vec'")

    pred_class = int(np.argmax(proba))
    label = "positivo" if pred_class == 1 else "negativo"
    confidence = float(proba[pred_class])
    return label, confidence, tokens


def top_tfidf_words(text: str, top_n: int = 5):
    """Retorna as palavras do texto com maior peso TF-IDF (interpretabilidade)."""
    artifacts = _load_artifacts()
    tokens = preprocess(text)
    clean = " ".join(tokens)
    vec = artifacts["tfidf"].transform([clean])
    feature_names = artifacts["tfidf"].get_feature_names_out()
    row = vec.toarray()[0]
    top_idx = row.argsort()[::-1][:top_n]
    return [(feature_names[i], round(float(row[i]), 3)) for i in top_idx if row[i] > 0]


if __name__ == "__main__":
    exemplos = [
        "This product is absolutely amazing, best purchase ever!",
        "Terrible quality, broke after one day, do not buy.",
    ]
    for ex in exemplos:
        label, conf, _ = predict_sentiment(ex, method="tfidf")
        print(f"[TF-IDF]    '{ex}' -> {label} ({conf:.2%})")
        label, conf, _ = predict_sentiment(ex, method="word2vec")
        print(f"[Word2Vec]  '{ex}' -> {label} ({conf:.2%})")
