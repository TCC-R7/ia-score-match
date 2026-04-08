# IA Score Match

Projeto simples de API para calcular similaridade entre um currículo (`cv`) e uma vaga (`vaga`) usando embeddings de linguagem.

## 🚀 Visão geral

- `app.py`: servidor Flask com endpoint `/match` (POST).
- `ia/matcher.py`: função `calcular_match(cv, vaga)` usando `SentenceTransformer` + `cosine_similarity`.

## 🛠️ Pré-requisitos

- Python 3.8+
- Repositório clonado

## 📦 Instalação

1. Crie virtualenv:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Instale dependências (ajuste se necessário):

```bash
pip install flask sentence-transformers scikit-learn
```

3. Se houver `requirements.txt`:

```bash
pip install -r requirements.txt
```

## ▶️ Executando

```bash
python app.py
```

Por padrão, o Flask roda em `http://127.0.0.1:5000`.

## 🔗 Como usar

Endpoint: `POST /match`

JSON de exemplo:

```json
{
  "cv": "Formação em Ciência da Computação, experiência em Python, machine learning e NLP.",
  "vaga": "Buscamos engenheiro de dados com skills em Python, NLP e modelagem de vetores de texto."
}
```

Curl:

```bash
curl -X POST http://127.0.0.1:5000/match \
  -H "Content-Type: application/json" \
  -d '{"cv":"texto do currículo", "vaga":"texto da vaga"}'
```

Resposta:

```json
{
  "pontuacao_match": 0.87,
  "pontuacao_embeddings": 0.91,
  "pontuacao_palavras_chave": 0.55,
  "habilidades_comuns": ["python", "nlp"],
}
```

## ⚠️ Observações

- A primeira inferência carrega o modelo, então a primeira requisição pode demorar.
- Garanta que `cv` e `vaga` são strings de texto em português/inglês.
- O matcher agora normaliza texto, remove palavras genéricas como cargos e mapeia sinônimos PT/EN (por exemplo, `developer` e `desenvolvedor`).
- O retorno inclui uma combinação de similaridade de embeddings e similaridade de palavras-chave, além de itens em comum e skills faltantes.
