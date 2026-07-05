"""
preprocessing.py
-----------------
Pipeline de pré-processamento de texto para o projeto de análise de
sentimento em reviews de produtos (Amazon).

Etapas implementadas (Camada 1 do fluxo de NLP):
    1. Limpeza (lowercase, remoção de pontuação/números/ruído)
    2. Tokenização (regex, sem dependência de download externo)
    3. Remoção de stopwords (lista embutida do scikit-learn)
    4. Stemming (nltk.PorterStemmer — algorítmico, não requer corpora
       baixados, o que mantém o projeto reprodutível offline)

Nota de design: optamos por Stemming (Porter) em vez de Lematização
(WordNetLemmatizer) porque a lematização do NLTK depende do corpus
'wordnet', que precisa ser baixado separadamente. Para manter o
pipeline 100% reprodutível com `pip install -r requirements.txt` e
sem downloads externos, usamos o stemmer, que é puramente algorítmico.
"""

import re
from typing import List

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stemmer = PorterStemmer()
_STOPWORDS = set(ENGLISH_STOP_WORDS)

_TOKEN_RE = re.compile(r"[a-zA-Z]+")


def clean_text(text: str) -> str:
    """Lowercase e remove tudo que não seja letra (pontuação, números)."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)  # remove URLs, por segurança
    return text


def tokenize(text: str) -> List[str]:
    """Tokenização simples baseada em regex (sem dependência de nltk.punkt)."""
    return _TOKEN_RE.findall(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def stem(tokens: List[str]) -> List[str]:
    return [_stemmer.stem(t) for t in tokens]


def preprocess(text: str) -> List[str]:
    """Pipeline completo: limpeza -> tokenização -> stopwords -> stemming.

    Retorna lista de tokens processados, pronta para:
      - juntar em string (TF-IDF)
      - usar diretamente (Word2Vec)
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = stem(tokens)
    return tokens


def preprocess_to_string(text: str) -> str:
    """Conveniência para TF-IDF, que espera strings, não listas de tokens."""
    return " ".join(preprocess(text))


if __name__ == "__main__":
    exemplo = "This product is absolutely amazing! I really loved it, best purchase ever."
    print("Original: ", exemplo)
    print("Tokens:   ", preprocess(exemplo))
    print("String:   ", preprocess_to_string(exemplo))
