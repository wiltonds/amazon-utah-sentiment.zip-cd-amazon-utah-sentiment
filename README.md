# 🛒 Sentiment Analysis — Amazon Reviews (Utah Brands Theme)

Pipeline clássico de NLP construído do zero — pré-processamento, vetorização
(TF-IDF e Word2Vec) e classificação de sentimento — com uma interface web em
Streamlit. Projeto de portfólio desenvolvido como preparação prática para a
bolsa de Inovação **ICT ITAÚ / Inova Talentos** (NLP, embeddings e RAG).

🔗 **Demo:** _[link do Streamlit Cloud após deploy]_

---

## Por que "Utah"?

Vivi e trabalhei em Salt Lake City, Utah, antes de voltar ao Brasil. O estado é
sede de diversas marcas de consumo conhecidas nos EUA — **Purple** (colchões),
**Blendtec** (liquidificadores), **Overstock** (e-commerce), **dōTERRA**
(óleos essenciais), **USANA** (suplementos) e **Vivint** (automação
residencial). Uso esses nomes como tema/demonstração no app.

> ⚠️ **Transparência metodológica:** não existe um dataset público de reviews
> da Amazon filtrado por estado do vendedor. Os exemplos de marcas de Utah no
> app são **frases ilustrativas escritas para demonstração**, não reviews
> reais coletados da Amazon. O modelo em si é treinado com um dataset
> acadêmico real (veja abaixo). Essa distinção é importante e está declarada
> também na interface do app.

---

## Dataset

**Sentiment Labelled Sentences** — Kotzias et al., *"From Group to Individual
Labels using Deep Features"*, KDD 2015 (UCI Machine Learning Repository).

- 1.000 reviews reais de acessórios de celular vendidos na Amazon
- 500 rotuladas como positivas, 500 como negativas (rotulagem manual)
- Formato: `sentença <TAB> score` (1 = positivo, 0 = negativo)

Arquivo em `data/raw/amazon_cells_labelled.txt`, com o `readme.txt` original do
dataset em `data/raw/DATASET_README.txt`.

---

## Metodologia

### 1. Pré-processamento (`src/preprocessing.py`)
Limpeza (lowercase, remoção de ruído) → tokenização (regex) → remoção de
stopwords (lista do scikit-learn) → stemming (`nltk.PorterStemmer`).

> Optamos por **stemming** em vez de lematização porque o `WordNetLemmatizer`
> do NLTK depende de um corpus (`wordnet`) que precisa ser baixado
> separadamente. O `PorterStemmer` é puramente algorítmico, o que mantém o
> projeto 100% reprodutível offline com um simples `pip install`.

### 2. Vetorização — duas abordagens comparadas (`src/features.py`)

| Abordagem | Como funciona | Acurácia no teste |
|---|---|---|
| **TF-IDF** | Pesa palavras por frequência no documento, penalizando termos comuns no corpus | **80,5%** |
| **Word2Vec** (treinado do zero, skip-gram) | Aprende embeddings a partir do contexto em que cada palavra aparece; documento = média dos vetores das suas palavras | **65,0%** |

### 3. Classificação
Regressão Logística (`scikit-learn`) para ambas as abordagens, permitindo
comparação justa (mesmo classificador, features diferentes).

### 4. Por que o TF-IDF ganhou do Word2Vec — o insight central do projeto

Embeddings aprendidos do zero (Word2Vec) precisam de **corpora muito
grandes** para captar relações semânticas úteis. Com apenas 1.000 documentos,
o modelo não tem dados suficientes — o resultado (65%, próximo de um
classificador aleatório em algumas classes) evidencia isso na prática.

É exatamente por esse motivo que, em aplicações reais de produção, usam-se
**embeddings pré-treinados** em corpora massivos (Sentence-BERT, embeddings da
OpenAI, etc.) em vez de treinar representações do zero em datasets pequenos —
o próximo passo natural deste projeto (ver Roadmap).

---

## Estrutura do repositório

```
amazon-utah-sentiment/
├── app/
│   └── streamlit_app.py       # Interface web
├── src/
│   ├── preprocessing.py       # Camada 1: limpeza, tokenização, stopwords, stemming
│   ├── features.py            # Camada 2: TF-IDF e Word2Vec
│   ├── train.py                # Treina, avalia e salva os modelos
│   └── predict.py              # Carrega modelos e expõe função de predição
├── data/
│   ├── raw/                   # Dataset original (Kotzias et al., 2015)
│   └── utah_brands_demo.py    # Exemplos ilustrativos (tema Utah)
├── models/                     # Artefatos treinados (gerados por train.py)
├── requirements.txt
└── README.md
```

---

## Como rodar localmente

```bash
git clone <seu-repo-aqui>
cd amazon-utah-sentiment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Treinar os modelos (gera os artefatos em /models)
python src/train.py

# Rodar o app
streamlit run app/streamlit_app.py
```

## Deploy no Streamlit Community Cloud

1. Suba este repositório para o seu GitHub (veja comandos abaixo).
2. Acesse [share.streamlit.io](https://share.streamlit.io) e conecte sua conta GitHub.
3. Clique em "New app", selecione o repositório, branch `main` e o arquivo
   `app/streamlit_app.py`.
4. **Importante:** o Streamlit Cloud não roda `train.py` automaticamente. Ou
   (a) faça commit da pasta `models/` com os artefatos já treinados (são
   arquivos pequenos, ok para este projeto), ou (b) adicione uma chamada a
   `train.py` no início do `streamlit_app.py` para treinar na primeira
   execução.

```bash
git init
git add .
git commit -m "Initial commit: sentiment analysis pipeline (TF-IDF + Word2Vec)"
git branch -M main
git remote add origin https://github.com/<seu-usuario>/amazon-utah-sentiment.git
git push -u origin main
```

---

## Roadmap (próximos passos planejados)

- [ ] Comparar com embeddings modernos via Hugging Face `pipeline("sentiment-analysis")`
- [ ] Fine-tuning simples de um modelo pré-treinado (PyTorch/TensorFlow)
- [ ] Indexar os reviews num banco vetorial (FAISS/ChromaDB) e construir uma
      camada de busca semântica
- [ ] Extensão para RAG: assistente que responde perguntas sobre política de
      devolução/garantia com base em documentos reais, usando o contexto
      recuperado (ex.: "posso devolver esse produto depois de 20 dias?")
- [ ] Avaliação de recuperação com métricas de recall@k / MRR

---

## Referência

Kotzias, D., Denil, M., De Freitas, N., & Smyth, P. (2015). *From Group to
Individual Labels Using Deep Features*. KDD 2015. Dataset disponível no
[UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Sentiment+Labelled+Sentences).

---

## Autor

Wilton Costa — Analista de Inteligência de Mercado (FIEA/SENAI-AL) | Mestrando
em Management com ênfase em Data Science (Faulkner University).
