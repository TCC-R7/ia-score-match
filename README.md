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


Os valores numéricos acima são apenas ilustrativos e serão preenchidos pela análise real.

Também é aceito o formato antigo com um único `cv` e uma única `vaga`. Nesse formato, é possível
informar `nome_curriculo` e `nome_vaga` para identificar o retorno.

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
- O `match_medio` é um score composto e explicável: `65%` cobertura das competências da vaga, `20%` similaridade semântica calibrada e `15%` cobertura textual dos termos relevantes da vaga. Quando a vaga não possui competências reconhecidas, os pesos passam a ser `65%` semântica e `35%` cobertura textual.
- O `score_medio` continua sendo a média bruta dos embeddings para diagnóstico. O retorno também inclui itens em comum e skills faltantes.
- O campo `componentes_match` mostra as três parcelas usadas no cálculo, permitindo auditar a nota no TCC. Textos normalizados exatamente iguais recebem `100%`.
