"""
streamlit_app.py
-----------------
Interface web do projeto de Análise de Sentimento em Reviews de
Produtos (tema: marcas de consumo sediadas em Utah, EUA).

Executar localmente:
    streamlit run app/streamlit_app.py
"""

import json
import os
import sys

import streamlit as st

# Permite importar os módulos de src/ e data/ independente de onde o
# streamlit for executado.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "data"))

from predict import predict_sentiment, top_tfidf_words  # noqa: E402
from utah_brands_demo import UTAH_BRAND_EXAMPLES  # noqa: E402

MODELS_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(page_title="Sentiment Analysis — Amazon Reviews", page_icon="🛒", layout="centered")

st.title("🛒 Análise de Sentimento em Reviews de Produtos")
st.caption("Tema: marcas de consumo sediadas em Utah, EUA — onde vivi antes de voltar ao Brasil.")

with st.expander("ℹ️ Sobre este projeto e os dados (leia antes de testar)"):
    st.markdown("""
    **Dataset de treino:** *Sentiment Labelled Sentences* (Kotzias et al., KDD 2015,
    UCI Machine Learning Repository) — 1.000 reviews reais de acessórios de celular
    vendidos na Amazon, rotuladas manualmente como positivas ou negativas.

    **Transparência importante:** não existe um dataset público de reviews da Amazon
    filtrado por estado do vendedor. Os exemplos de marcas de Utah disponíveis abaixo
    (Purple, Blendtec, Overstock, dōTERRA, USANA, Vivint) são **frases ilustrativas
    escritas para demonstração**, não reviews reais coletados da Amazon. A conexão com
    Utah é temática/pessoal, não uma amostra de dados real.

    **Metodologia:** o texto passa por um pipeline de pré-processamento (limpeza,
    tokenização, remoção de stopwords, stemming) e depois é vetorizado de duas formas
    diferentes, para comparação:

    - **TF-IDF**: pesa palavras por frequência/raridade no corpus. Acurácia no teste: **80,5%**.
    - **Word2Vec** (treinado do zero neste corpus pequeno): aprende embeddings a partir
      do contexto. Acurácia no teste: **65,0%**.

    O TF-IDF superou o Word2Vec porque embeddings precisam de corpus muito maiores para
    aprender representações úteis — com apenas 1.000 documentos, o Word2Vec não teve
    dados suficientes. É exatamente por isso que, em produção, se usam embeddings
    **pré-treinados** em corpora massivos (Sentence-BERT, modelos da OpenAI etc.) em vez
    de treinar do zero.
    """)

method_label = st.radio(
    "Escolha a abordagem de vetorização:",
    ["TF-IDF (estatística de frequência)", "Word2Vec (embeddings, treinado neste corpus)"],
    horizontal=False,
)
method = "tfidf" if method_label.startswith("TF-IDF") else "word2vec"

st.subheader("Exemplos temáticos (marcas de Utah)")
cols = st.columns(2)
selected_example = None
for i, ex in enumerate(UTAH_BRAND_EXAMPLES):
    col = cols[i % 2]
    if col.button(f"{ex['brand'].split(' (')[0]}: \"{ex['text'][:40]}...\"", key=f"ex_{i}"):
        selected_example = ex["text"]

st.subheader("Ou digite/cole seu próprio texto")
default_text = selected_example if selected_example else ""
user_text = st.text_area("Texto do review (em inglês, mesmo idioma do dataset de treino):",
                          value=default_text, height=100)

if st.button("Analisar sentimento", type="primary"):
    if not user_text.strip():
        st.warning("Digite ou selecione um texto primeiro.")
    elif not os.path.exists(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")):
        st.error("Modelos não encontrados em /models. Rode `python src/train.py` primeiro.")
    else:
        label, confidence, tokens = predict_sentiment(user_text, method=method)
        emoji = "😊" if label == "positivo" else "😞"
        color = "green" if label == "positivo" else "red"
        st.markdown(f"### {emoji} Sentimento: :{color}[{label.upper()}]")
        st.progress(confidence)
        st.caption(f"Confiança do modelo: {confidence:.1%}")

        with st.expander("Ver detalhes do processamento"):
            st.write("**Tokens após pré-processamento:**", tokens)
            if method == "tfidf":
                top_words = top_tfidf_words(user_text)
                if top_words:
                    st.write("**Palavras com maior peso TF-IDF neste texto:**")
                    for word, weight in top_words:
                        st.write(f"- `{word}`: {weight}")

st.divider()
st.caption(
    "Projeto de portfólio — pipeline clássico de NLP (TF-IDF + Word2Vec) construído "
    "do zero como preparação para a bolsa de Inovação ICT ITAÚ / Inova Talentos. "
    "Próximos passos planejados: comparação com embeddings modernos (Hugging Face "
    "pipelines) e extensão para um pipeline de RAG sobre políticas de e-commerce."
)
