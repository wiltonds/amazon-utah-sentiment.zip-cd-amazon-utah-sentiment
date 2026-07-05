"""
train.py
--------
Script principal de treino. Executa o pipeline completo:

    1. Carrega o dataset (amazon_cells_labelled.txt)
    2. Pré-processa (Camada 1)
    3. Vetoriza com TF-IDF e com Word2Vec (Camada 2)
    4. Treina um classificador (Regressão Logística) para cada abordagem
    5. Avalia e compara as duas (acurácia, precisão, recall, F1)
    6. Salva os artefatos treinados em /models para uso no app Streamlit

Uso:
    python src/train.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from features import build_tfidf_vectorizer, corpus_to_w2v_matrix, train_word2vec
from preprocessing import preprocess, preprocess_to_string

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "amazon_cells_labelled.txt")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["text", "label"])
    df = df.dropna().reset_index(drop=True)
    return df


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("1) Carregando dados...")
    df = load_data()
    print(f"   {len(df)} reviews carregadas ({df['label'].sum()} positivas, "
          f"{len(df) - df['label'].sum()} negativas)")

    print("2) Pré-processando (limpeza, tokenização, stopwords, stemming)...")
    df["tokens"] = df["text"].apply(preprocess)
    df["clean_text"] = df["tokens"].apply(lambda toks: " ".join(toks))

    X_train_text, X_test_text, y_train, y_test, train_tokens, test_tokens = train_test_split(
        df["clean_text"], df["label"], df["tokens"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"],
    )

    results = {}

    # -----------------------------------------------------------------
    # Abordagem A: TF-IDF + Regressão Logística
    # -----------------------------------------------------------------
    print("\n3A) Treinando abordagem TF-IDF...")
    tfidf = build_tfidf_vectorizer(X_train_text.tolist())
    X_train_tfidf = tfidf.transform(X_train_text)
    X_test_tfidf = tfidf.transform(X_test_text)

    clf_tfidf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf_tfidf.fit(X_train_tfidf, y_train)
    preds_tfidf = clf_tfidf.predict(X_test_tfidf)
    acc_tfidf = accuracy_score(y_test, preds_tfidf)
    print(f"    Acurácia TF-IDF: {acc_tfidf:.3f}")
    print(classification_report(y_test, preds_tfidf, target_names=["negativo", "positivo"]))
    results["tfidf"] = {"accuracy": acc_tfidf}

    # -----------------------------------------------------------------
    # Abordagem B: Word2Vec (média de vetores) + Regressão Logística
    # -----------------------------------------------------------------
    print("\n3B) Treinando abordagem Word2Vec...")
    w2v_model = train_word2vec(train_tokens.tolist())
    X_train_w2v = corpus_to_w2v_matrix(w2v_model, train_tokens.tolist())
    X_test_w2v = corpus_to_w2v_matrix(w2v_model, test_tokens.tolist())

    clf_w2v = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf_w2v.fit(X_train_w2v, y_train)
    preds_w2v = clf_w2v.predict(X_test_w2v)
    acc_w2v = accuracy_score(y_test, preds_w2v)
    print(f"    Acurácia Word2Vec: {acc_w2v:.3f}")
    print(classification_report(y_test, preds_w2v, target_names=["negativo", "positivo"]))
    results["word2vec"] = {"accuracy": acc_w2v}

    # -----------------------------------------------------------------
    # Salvando artefatos
    # -----------------------------------------------------------------
    print("\n4) Salvando modelos em /models ...")
    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(clf_tfidf, os.path.join(MODELS_DIR, "clf_tfidf.joblib"))
    w2v_model.save(os.path.join(MODELS_DIR, "word2vec.model"))
    joblib.dump(clf_w2v, os.path.join(MODELS_DIR, "clf_word2vec.joblib"))

    with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Comparação final ===")
    for approach, metrics in results.items():
        print(f"  {approach:10s} -> acurácia = {metrics['accuracy']:.3f}")
    print("\nConcluído. Artefatos salvos em /models.")


if __name__ == "__main__":
    main()
