import time

from sentence_transformers import SentenceTransformer


MODELOS = [
    "paraphrase-multilingual-MiniLM-L12-v2",
    "google/embeddinggemma-300m",
    "intfloat/multilingual-e5-base",
    "jinaai/jina-embeddings-v3",
]


CV = """
Desenvolvedor Python com experiência em APIs REST,
AWS, Docker, PostgreSQL e arquitetura de microsserviços.
"""

VAGA = """
Desenvolvedor Python com experiência em Cloud,
APIs REST, Docker, AWS e arquitetura de microsserviços.
"""


for nome in MODELOS:

    print("\n" + "=" * 80)
    print(f"TESTANDO: {nome}")
    print("=" * 80)

    inicio = time.perf_counter()

    try:

        # --------------------------------------------------
        # CARREGAMENTO
        # --------------------------------------------------

        if nome == "jinaai/jina-embeddings-v3":

            model = SentenceTransformer(
                nome,
                trust_remote_code=True
            )

        else:

            model = SentenceTransformer(nome)

        tempo_carregamento = (
            time.perf_counter() - inicio
        )

        print(
            f"✓ Modelo carregado em "
            f"{tempo_carregamento:.2f}s"
        )

        # --------------------------------------------------
        # EMBEDDINGS
        # --------------------------------------------------

        inicio = time.perf_counter()

        if nome == "google/embeddinggemma-300m":

            emb_cv = model.encode_document(CV)
            emb_vaga = model.encode_query(VAGA)

        elif nome == "intfloat/multilingual-e5-base":

            emb_cv = model.encode(
                "passage: " + CV
            )

            emb_vaga = model.encode(
                "query: " + VAGA
            )

        elif nome == "jinaai/jina-embeddings-v3":

            emb_cv = model.encode(
                CV,
                task="retrieval.passage"
            )

            emb_vaga = model.encode(
                VAGA,
                task="retrieval.query"
            )

        else:

            emb_cv = model.encode(CV)
            emb_vaga = model.encode(VAGA)

        tempo_embedding = (
            time.perf_counter() - inicio
        )

        print(
            f"✓ Embeddings gerados em "
            f"{tempo_embedding:.4f}s"
        )

        # --------------------------------------------------
        # DIMENSÃO
        # --------------------------------------------------

        print(
            f"Dimensão CV: {len(emb_cv)}"
        )

        print(
            f"Dimensão Vaga: {len(emb_vaga)}"
        )

        print("✓ TESTE OK")

    except Exception as e:

        print("✗ ERRO")

        print(
            f"Tipo: {type(e).__name__}"
        )

        print(
            f"Mensagem: {e}"
        )