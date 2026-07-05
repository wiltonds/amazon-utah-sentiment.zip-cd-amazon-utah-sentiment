"""
features.py
------------
Camada 2 do fluxo de NLP: transformar texto pré-processado em vetores
numéricos, usando duas abordagens clássicas para comparação:

    A) TF-IDF (estatística de frequência, sem noção de significado)
    B) Word2Vec (embeddings aprendidos a partir do contexto)

Essa comparação é o núcleo pedagógico do projeto: mostrar, na prática,
a diferença entre "contar palavras com peso" e "aprender significado".
"""

from typing import List

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# A) TF-IDF
# ---------------------------------------------------------------------------

def build_tfidf_vectorizer(corpus: List[str], max_features: int = 3000) -> TfidfVectorizer:
    """Ajusta um TfidfVectorizer sobre o corpus (já pré-processado em string)."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    vectorizer.fit(corpus)
    return vectorizer


# ---------------------------------------------------------------------------
# B) Word2Vec
# ---------------------------------------------------------------------------

def train_word2vec(tokenized_corpus: List[List[str]], vector_size: int = 100,
                    window: int = 5, min_count: int = 1, epochs: int = 30) -> Word2Vec:
    """Treina um modelo Word2Vec (arquitetura Skip-gram) sobre o corpus.

    Corpus pequeno (1000 documentos) -> usamos min_count=1 e mais épocas
    para compensar a base pequena.
    """
    model = Word2Vec(
        sentences=tokenized_corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,  # skip-gram (melhor para corpora pequenos que CBOW)
        epochs=epochs,
        seed=42,
    )
    return model


def document_vector(model: Word2Vec, tokens: List[str]) -> np.ndarray:
    """Representa um documento como a média dos vetores das suas palavras.

    É a forma mais simples e comum de ir de "vetor por palavra" para
    "vetor por documento" quando não se usa um modelo de frase dedicado
    (como Sentence-BERT).
    """
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def corpus_to_w2v_matrix(model: Word2Vec, tokenized_corpus: List[List[str]]) -> np.ndarray:
    return np.vstack([document_vector(model, tokens) for tokens in tokenized_corpus])
