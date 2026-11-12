import re
import time
import unicodedata

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# MODELOS
# ============================================================

MODELS = [
    {
        "name": "paraphrase-multilingual-MiniLM-L12-v2",
        "type": "normal"
    },
    {
        "name": "google/embeddinggemma-300m",
        "type": "embeddinggemma"
    },
    {
        "name": "intfloat/multilingual-e5-base",
        "type": "e5"
    }

]


# ============================================================
# CACHE DOS MODELOS
# ============================================================

LOADED_MODELS = {}


# ============================================================
# COMPETÊNCIAS CONHECIDAS
# ============================================================

KNOWN_SKILLS = [

    # --------------------------------------------------------
    # PROGRAMMING LANGUAGES
    # --------------------------------------------------------

    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "Kotlin",
    "C",
    "C++",
    "C#",
    "Go",
    "Rust",
    "PHP",
    "Ruby",
    "Swift",

    # --------------------------------------------------------
    # BACKEND
    # --------------------------------------------------------

    "Flask",
    "Django",
    "FastAPI",
    "Spring Boot",
    "Spring",
    "Node.js",
    "Express",
    ".NET",

    # --------------------------------------------------------
    # FRONTEND
    # --------------------------------------------------------

    "React",
    "Angular",
    "Vue",
    "Next.js",
    "HTML",
    "CSS",

    # --------------------------------------------------------
    # DATABASE
    # --------------------------------------------------------

    "MySQL",
    "PostgreSQL",
    "MongoDB",
    "SQLite",
    "Oracle",
    "SQL Server",
    "Redis",
    "DynamoDB",

    # --------------------------------------------------------
    # CLOUD
    # --------------------------------------------------------

    "AWS",
    "Azure",
    "Google Cloud",
    "GCP",

    # --------------------------------------------------------
    # AWS
    # --------------------------------------------------------

    "Lambda",
    "S3",
    "EC2",
    "DynamoDB",
    "RDS",
    "ECS",
    "EKS",
    "SNS",
    "SQS",
    "CloudFormation",
    "CloudWatch",

    # --------------------------------------------------------
    # DEVOPS
    # --------------------------------------------------------

    "Docker",
    "Kubernetes",
    "Terraform",
    "Git",
    "GitHub",
    "GitLab",
    "Jenkins",
    "CI/CD",

    # --------------------------------------------------------
    # APIS
    # --------------------------------------------------------

    "REST API",
    "REST",
    "API",
    "APIs",
    "GraphQL",

    # --------------------------------------------------------
    # DATA / AI
    # --------------------------------------------------------

    "Machine Learning",
    "Deep Learning",
    "Artificial Intelligence",
    "AI",
    "NLP",
    "Natural Language Processing",
    "Pandas",
    "NumPy",
    "Scikit-learn",
    "PyTorch",
    "TensorFlow",

    # --------------------------------------------------------
    # ARCHITECTURE
    # --------------------------------------------------------

    "Microservices",
    "Arquitetura de sistemas",
    "Arquitetura de software",
    "Cloud Computing",

    # --------------------------------------------------------
    # METHODOLOGIES
    # --------------------------------------------------------

    "Scrum",
    "Kanban",
    "Agile",

    # --------------------------------------------------------
    # TOOLS
    # --------------------------------------------------------

    "Linux",
    "Windows",
    "MacOS",
    "Postman",
    "Insomnia",
]


# ============================================================
# ALIASES / SINÔNIMOS
# ============================================================
#
# A chave representa a competência CANÔNICA.
#
# Os valores representam formas diferentes de escrever
# a mesma competência.
#
# Exemplo:
#
# AWS
# Amazon Web Services
# Amazon AWS
#
# serão tratados como:
#
# AWS
#
# ============================================================

SKILL_ALIASES = {

    "Python": [
        "python",
        "python 3",
        "python3",
    ],

    "JavaScript": [
        "javascript",
        "java script",
        "js",
    ],

    "TypeScript": [
        "typescript",
        "type script",
        "ts",
    ],

    "C++": [
        "c++",
    ],

    "C#": [
        "c#",
        "c sharp",
    ],

    "Node.js": [
        "node.js",
        "nodejs",
        "node js",
        "node",
    ],

    "Next.js": [
        "next.js",
        "nextjs",
        "next js",
    ],

    "React": [
        "react",
        "react.js",
        "reactjs",
        "react js",
    ],

    "Vue": [
        "vue",
        "vue.js",
        "vuejs",
        "vue js",
    ],

    "Spring Boot": [
        "spring boot",
        "springboot",
    ],

    "Spring": [
        "spring framework",
    ],

    "PostgreSQL": [
        "postgresql",
        "postgres",
        "postgre sql",
    ],

    "MySQL": [
        "mysql",
        "my sql",
    ],

    "MongoDB": [
        "mongodb",
        "mongo db",
        "mongo",
    ],

    "SQL Server": [
        "sql server",
        "microsoft sql server",
        "mssql",
    ],

    "AWS": [
        "aws",
        "amazon web services",
        "amazon aws",
    ],

    "Google Cloud": [
        "google cloud",
        "google cloud platform",
        "gcp",
    ],

    "Kubernetes": [
        "kubernetes",
        "k8s",
    ],

    "Docker": [
        "docker",
    ],

    "Terraform": [
        "terraform",
    ],

    "GitHub": [
        "github",
        "git hub",
    ],

    "GitLab": [
        "gitlab",
        "git lab",
    ],

    "CI/CD": [
        "ci/cd",
        "ci cd",
        "cicd",
        "continuous integration",
        "continuous delivery",
        "continuous deployment",
    ],

    "REST API": [
        "rest api",
        "rest apis",
        "api rest",
        "apis rest",
        "restful api",
        "restful apis",
        "restful",
    ],

    "GraphQL": [
        "graphql",
        "graph ql",
    ],

    "Machine Learning": [
        "machine learning",
        "machine-learning",
    ],

    "Deep Learning": [
        "deep learning",
        "deep-learning",
    ],

    "Artificial Intelligence": [
        "artificial intelligence",
        "artificial-intelligence",
    ],

    "Natural Language Processing": [
        "natural language processing",
        "natural-language processing",
    ],

    "Scikit-learn": [
        "scikit-learn",
        "scikit learn",
        "sklearn",
    ],

    "Pandas": [
        "pandas",
    ],

    "NumPy": [
        "numpy",
        "num py",
    ],

    "PyTorch": [
        "pytorch",
        "py torch",
    ],

    "TensorFlow": [
        "tensorflow",
        "tensor flow",
    ],

    "Cloud Computing": [
        "cloud computing",
        "cloud",
    ],

    "Microservices": [
        "microservices",
        "microservices architecture",
        "arquitetura de microsservicos",
    ],

    "MacOS": [
        "macos",
        "mac os",
        "osx",
        "os x",
    ],

    "API": [
        "api",
    ],

    "APIs": [
        "apis",
    ],
}


# ============================================================
# NORMALIZAÇÃO DE TEXTO
# ============================================================

def normalize_text(text):

    if text is None:
        return ""

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove acentos
    text = unicodedata.normalize(
        "NFKD",
        text
    )

    text = "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )

    # Normaliza espaços
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# NORMALIZAR COMPETÊNCIA
# ============================================================

def normalize_skill(skill):

    return normalize_text(skill).strip()


# ============================================================
# CONSTRUIR MAPA DE ALIASES
# ============================================================

def build_alias_map():

    alias_map = {}

    # Primeiro adicionamos as competências canônicas
    for skill in KNOWN_SKILLS:

        normalized = normalize_skill(skill)

        alias_map[normalized] = skill

    # Depois adicionamos os aliases
    for canonical, aliases in SKILL_ALIASES.items():

        # Garante que a competência canônica exista
        if canonical not in KNOWN_SKILLS:
            KNOWN_SKILLS.append(canonical)

        alias_map[
            normalize_skill(canonical)
        ] = canonical

        for alias in aliases:

            alias_map[
                normalize_skill(alias)
            ] = canonical

    return alias_map


SKILL_ALIAS_MAP = build_alias_map()


# ============================================================
# CRIAR PADRÕES REGEX
# ============================================================

def build_skill_patterns():

    patterns = []

    for normalized_alias, canonical in SKILL_ALIAS_MAP.items():

        if not normalized_alias:
            continue

        pattern = re.compile(
            r"(?<!\w)"
            + re.escape(normalized_alias)
            + r"(?!\w)",
            re.IGNORECASE
        )

        patterns.append(
            {
                "pattern": pattern,
                "canonical": canonical,
                "alias": normalized_alias,
            }
        )

    # Maior primeiro
    patterns.sort(
        key=lambda item: len(item["alias"]),
        reverse=True
    )

    return patterns


SKILL_PATTERNS = build_skill_patterns()


# ============================================================
# EXTRAIR COMPETÊNCIAS
# ============================================================

def extract_skills(text):

    normalized_text = normalize_text(text)

    encontradas = []

    competencias_encontradas = set()

    # --------------------------------------------------------
    # Procurar cada competência
    # --------------------------------------------------------

    for item in SKILL_PATTERNS:

        pattern = item["pattern"]
        canonical = item["canonical"]

        # Já encontramos essa competência
        if canonical in competencias_encontradas:
            continue

        if pattern.search(normalized_text):

            competencias_encontradas.add(
                canonical
            )

            encontradas.append(
                canonical
            )

    return encontradas


# ============================================================
# COMPARAR COMPETÊNCIAS
# ============================================================

def analyze_skills(cv, vaga):

    # --------------------------------------------------------
    # Extrair competências
    # --------------------------------------------------------

    skills_cv = extract_skills(cv)

    skills_vaga = extract_skills(vaga)

    # --------------------------------------------------------
    # Mapas normalizados
    # --------------------------------------------------------

    cv_map = {
        normalize_skill(skill): skill
        for skill in skills_cv
    }

    vaga_map = {
        normalize_skill(skill): skill
        for skill in skills_vaga
    }

    cv_set = set(
        cv_map.keys()
    )

    vaga_set = set(
        vaga_map.keys()
    )

    # --------------------------------------------------------
    # COMPETÊNCIAS EM COMUM
    # --------------------------------------------------------

    comuns = []

    for skill in skills_vaga:

        normalized = normalize_skill(skill)

        if normalized in cv_set:

            comuns.append(
                skill
            )

    # --------------------------------------------------------
    # COMPETÊNCIAS DA VAGA NÃO ENCONTRADAS NO CV
    # --------------------------------------------------------

    vaga_nao_encontradas = []

    for skill in skills_vaga:

        normalized = normalize_skill(skill)

        if normalized not in cv_set:

            vaga_nao_encontradas.append(
                skill
            )

    # --------------------------------------------------------
    # COMPETÊNCIAS DO CV NÃO EXIGIDAS NA VAGA
    # --------------------------------------------------------

    cv_nao_exigidas = []

    for skill in skills_cv:

        normalized = normalize_skill(skill)

        if normalized not in vaga_set:

            cv_nao_exigidas.append(
                skill
            )

    # --------------------------------------------------------
    # PERCENTUAL
    # --------------------------------------------------------

    if len(skills_vaga) > 0:

        percentual_competencias = (
            len(comuns)
            /
            len(skills_vaga)
        ) * 100

    else:

        percentual_competencias = 0.0

    return {

        "competencias_cv": skills_cv,

        "competencias_vaga": skills_vaga,

        "competencias_em_comum": comuns,

        "competencias_vaga_nao_encontradas": (
            vaga_nao_encontradas
        ),

        "competencias_cv_nao_exigidas": (
            cv_nao_exigidas
        ),

        "percentual_competencias": round(
            percentual_competencias,
            2
        )
    }


# ============================================================
# CARREGAR MODELO
# ============================================================

def load_model(model_info):

    name = model_info["name"]
    model_type = model_info["type"]

    # --------------------------------------------------------
    # JÁ CARREGADO
    # --------------------------------------------------------

    if name in LOADED_MODELS:

        return (
            LOADED_MODELS[name],
            0.0,
            False
        )

    # --------------------------------------------------------
    # CARREGAR
    # --------------------------------------------------------

    inicio = time.perf_counter()

    try:

        if model_type == "jina":

            model = SentenceTransformer(
                name,
                trust_remote_code=True
            )

        else:

            model = SentenceTransformer(
                name
            )

        tempo_carregamento = (
            time.perf_counter()
            -
            inicio
        )

        LOADED_MODELS[name] = model

        print()
        print("=" * 80)
        print(
            f"MODELO CARREGADO: {name}"
        )
        print(
            f"Tempo de carregamento: "
            f"{tempo_carregamento:.4f}s"
        )
        print("=" * 80)

        return (
            model,
            tempo_carregamento,
            True
        )

    except Exception as e:

        print()
        print("=" * 80)
        print(
            f"ERRO AO CARREGAR MODELO: {name}"
        )
        print(
            f"Tipo: {type(e).__name__}"
        )
        print(
            f"Mensagem: {e}"
        )
        print("=" * 80)

        raise


# ============================================================
# GERAR EMBEDDING
# ============================================================

def generate_embedding(
    model,
    model_type,
    text,
    tipo
):

    # --------------------------------------------------------
    # EMBEDDINGGEMMA
    # --------------------------------------------------------

    if model_type == "embeddinggemma":

        if tipo == "query":

            return model.encode_query(
                text
            )

        return model.encode_document(
            text
        )

    # --------------------------------------------------------
    # E5
    # --------------------------------------------------------

    if model_type == "e5":

        if tipo == "query":

            text = "query: " + text

        else:

            text = "passage: " + text

        return model.encode(
            text
        )

    # --------------------------------------------------------
    # JINA
    # --------------------------------------------------------

    if model_type == "jina":

        if tipo == "query":

            return model.encode(
                text,
                task="retrieval.query"
            )

        return model.encode(
            text,
            task="retrieval.passage"
        )

    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    return model.encode(
        text
    )


# ============================================================
# CALCULAR MATCH DE UM MODELO
# ============================================================

MATCH_STOPWORDS = {
    "a", "as", "o", "os", "um", "uma", "de", "do", "da", "dos",
    "das", "em", "no", "na", "nos", "nas", "para", "por", "com",
    "sem", "e", "ou", "que", "the", "a", "an", "of", "in", "on",
    "for", "with", "and", "or", "to", "from"
}


def extract_relevant_tokens(text):

    tokens = re.findall(
        r"[a-z0-9]+(?:[+#./-][a-z0-9]+)*",
        normalize_text(text)
    )

    return {
        token
        for token in tokens
        if token not in MATCH_STOPWORDS
        and len(token) > 1
    }


def calculate_textual_overlap(cv, vaga):

    vaga_tokens = extract_relevant_tokens(vaga)

    if not vaga_tokens:
        return 0.0

    cv_tokens = extract_relevant_tokens(cv)

    return round(
        len(cv_tokens.intersection(vaga_tokens))
        /
        len(vaga_tokens)
        * 100,
        2
    )


def calculate_match_components(
    score,
    skill_analysis,
    cv=None,
    vaga=None
):

    semantic_score = max(
        0.0,
        min(
            100.0,
            ((score - 0.35) / 0.45) * 100
        )
    )

    skills_score = skill_analysis["percentual_competencias"]

    if cv is not None and vaga is not None:
        textual_score = calculate_textual_overlap(cv, vaga)
    else:
        textual_score = 0.0

    if skill_analysis["competencias_vaga"]:

        match_score = (
            skills_score * 0.65
            + semantic_score * 0.20
            + textual_score * 0.15
        )

    else:

        match_score = (
            semantic_score * 0.65
            + textual_score * 0.35
        )

    if (
        cv is not None
        and vaga is not None
        and normalize_text(cv) == normalize_text(vaga)
    ):
        match_score = 100.0

    return {
        "competencias": round(skills_score, 2),
        "semantica": round(semantic_score, 2),
        "textual": round(textual_score, 2),
        "final": round(
            max(
                0.0,
                min(100.0, match_score)
            ),
            2
        )
    }

def calibrate_match_score(
    score,
    skill_analysis,
    cv=None,
    vaga=None
):

    return calculate_match_components(
        score,
        skill_analysis,
        cv,
        vaga
    )["final"]

def calculate_model_match(
    model_info,
    cv,
    vaga,
    skill_analysis
):

    name = model_info["name"]
    model_type = model_info["type"]

    print()
    print("-" * 80)
    print(
        f"ANALISANDO COM: {name}"
    )
    print("-" * 80)

    # ========================================================
    # CARREGAR MODELO
    # ========================================================

    (
        model,
        tempo_carregamento,
        foi_carregado
    ) = load_model(
        model_info
    )

    # ========================================================
    # TOKENIZAÇÃO
    # ========================================================

    inicio = time.perf_counter()

    tokenizer = model.tokenizer

    tokens_cv = tokenizer(
        cv,
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    tokens_vaga = tokenizer(
        vaga,
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    tempo_tokenizacao = (
        time.perf_counter()
        -
        inicio
    )

    quantidade_tokens_cv = len(
        tokens_cv
    )

    quantidade_tokens_vaga = len(
        tokens_vaga
    )

    # ========================================================
    # EMBEDDINGS
    # ========================================================

    inicio = time.perf_counter()

    emb_cv = generate_embedding(
        model,
        model_type,
        cv,
        "document"
    )

    emb_vaga = generate_embedding(
        model,
        model_type,
        vaga,
        "query"
    )

    tempo_embeddings = (
        time.perf_counter()
        -
        inicio
    )

    # ========================================================
    # DIMENSÃO
    # ========================================================

    dimensao_cv = len(
        emb_cv
    )

    dimensao_vaga = len(
        emb_vaga
    )

    # ========================================================
    # COSINE SIMILARITY
    # ========================================================

    inicio = time.perf_counter()

    score = float(
        cosine_similarity(
            [emb_cv],
            [emb_vaga]
        )[0][0]
    )

    tempo_cosine = (
        time.perf_counter()
        -
        inicio
    )

    # ========================================================
    # MATCH SEMÂNTICO
    # ========================================================

    match_percentual = calibrate_match_score(
        score,
        skill_analysis,
        cv,
        vaga
    )

    match_components = calculate_match_components(
        score,
        skill_analysis,
        cv,
        vaga
    )

    # ========================================================
    # TEMPO TOTAL
    # ========================================================

    tempo_analise = (
        tempo_tokenizacao
        +
        tempo_embeddings
        +
        tempo_cosine
    )

    # ========================================================
    # RESULTADO
    # ========================================================

    resultado = {

        "modelo": name,

        "status": "OK",

        # ----------------------------------------------------
        # MATCH SEMÂNTICO
        # ----------------------------------------------------

        "score": round(
            score,
            4
        ),

        "match": round(
            match_percentual,
            2
        ),

        "componentes_match": match_components,

        # ----------------------------------------------------
        # COMPETÊNCIAS
        # ----------------------------------------------------

        "competencias_em_comum": (
            skill_analysis[
                "competencias_em_comum"
            ]
        ),

        "competencias_vaga_nao_encontradas": (
            skill_analysis[
                "competencias_vaga_nao_encontradas"
            ]
        ),

        "competencias_cv_nao_exigidas": (
            skill_analysis[
                "competencias_cv_nao_exigidas"
            ]
        ),

        "percentual_competencias": (
            skill_analysis[
                "percentual_competencias"
            ]
        ),

        # ----------------------------------------------------
        # INFORMAÇÕES DO MODELO
        # ----------------------------------------------------

        "dimensao": dimensao_cv,

        "dimensao_cv": dimensao_cv,

        "dimensao_vaga": dimensao_vaga,

        "tokens_cv": (
            quantidade_tokens_cv
        ),

        "tokens_vaga": (
            quantidade_tokens_vaga
        ),

        "tokens_total": (
            quantidade_tokens_cv
            +
            quantidade_tokens_vaga
        ),

        # ----------------------------------------------------
        # TEMPOS
        # ----------------------------------------------------

        "tempo_carregamento": round(
            tempo_carregamento,
            4
        ),

        "modelo_ja_carregado": (
            not foi_carregado
        ),

        "tempo_tokenizacao": round(
            tempo_tokenizacao,
            4
        ),

        "tempo_embeddings": round(
            tempo_embeddings,
            4
        ),

        "tempo_cosine": round(
            tempo_cosine,
            6
        ),

        "tempo_analise": round(
            tempo_analise,
            4
        )
    }

    # ========================================================
    # LOG
    # ========================================================

    print(
        f"Score:               {score:.4f}"
    )

    print(
        f"Match:               {match_percentual:.2f}%"
    )

    print(
        f"Competências comuns: "
        f"{len(skill_analysis['competencias_em_comum'])}"
    )

    print(
        f"Competências da vaga não encontradas: "
        f"{len(skill_analysis['competencias_vaga_nao_encontradas'])}"
    )

    print(
        f"Competências do CV não exigidas: "
        f"{len(skill_analysis['competencias_cv_nao_exigidas'])}"
    )

    print(
        f"Dimensão:            {dimensao_cv}"
    )

    print(
        f"Tokens CV:           {quantidade_tokens_cv}"
    )

    print(
        f"Tokens Vaga:         {quantidade_tokens_vaga}"
    )

    print(
        f"Tokenização:         {tempo_tokenizacao:.4f}s"
    )

    print(
        f"Embeddings:          {tempo_embeddings:.4f}s"
    )

    print(
        f"Cosine:              {tempo_cosine:.6f}s"
    )

    print(
        f"Análise:             {tempo_analise:.4f}s"
    )

    return resultado


# ============================================================
# CALCULAR MATCH
# ============================================================

def calcular_match(
    cv,
    vaga
):

    inicio_total = time.perf_counter()

    resultados = []

    print()
    print()
    print("#" * 80)
    print("# NOVA ANÁLISE")
    print("#" * 80)

    # ========================================================
    # ANÁLISE DE COMPETÊNCIAS
    # ========================================================
    #
    # IMPORTANTE:
    #
    # Essa análise NÃO depende dos embeddings.
    #
    # Portanto:
    #
    # CV     = Python
    # VAGA   = Python
    #
    # resultado:
    #
    # Python -> competência em comum
    #
    # mesmo que um modelo de embedding apresente
    # similaridade baixa.
    #
    # ========================================================

    skill_analysis = analyze_skills(
        cv,
        vaga
    )

    print()
    print(
        "COMPETÊNCIAS ENCONTRADAS"
    )

    print(
        f"CV: {skill_analysis['competencias_cv']}"
    )

    print(
        f"Vaga: {skill_analysis['competencias_vaga']}"
    )

    print(
        f"Em comum: "
        f"{skill_analysis['competencias_em_comum']}"
    )

    print(
        f"Vaga não encontradas: "
        f"{skill_analysis['competencias_vaga_nao_encontradas']}"
    )

    print(
        f"CV não exigidas: "
        f"{skill_analysis['competencias_cv_nao_exigidas']}"
    )

    print(
        f"Percentual de competências: "
        f"{skill_analysis['percentual_competencias']:.2f}%"
    )

    # ========================================================
    # EXECUTAR MODELOS
    # ========================================================

    for model_info in MODELS:

        try:

            resultado = calculate_model_match(
                model_info,
                cv,
                vaga,
                skill_analysis
            )

            resultados.append(
                resultado
            )

        except Exception as e:

            print()
            print(
                f"✗ ERRO NO MODELO: "
                f"{model_info['name']}"
            )

            print(
                f"Tipo: {type(e).__name__}"
            )

            print(
                f"Mensagem: {e}"
            )

            resultados.append(
                {
                    "modelo": model_info["name"],
                    "status": "ERRO",
                    "erro": str(e)
                }
            )

    # ========================================================
    # TEMPO TOTAL
    # ========================================================

    tempo_total = (
        time.perf_counter()
        -
        inicio_total
    )

    # ========================================================
    # SCORES
    # ========================================================

    scores_validos = [
        resultado["score"]
        for resultado in resultados
        if resultado["status"] == "OK"
    ]

    # ========================================================
    # SCORE MÉDIO
    # ========================================================

    if scores_validos:

        score_medio = (
            sum(scores_validos)
            /
            len(scores_validos)
        )

    else:

        score_medio = 0.0

    # ========================================================
    # MATCH MÉDIO
    # ========================================================

    matches_validos = [
        resultado["match"]
        for resultado in resultados
        if resultado["status"] == "OK"
    ]

    if matches_validos:

        match_medio = (
            sum(matches_validos)
            /
            len(matches_validos)
        )

    else:

        match_medio = 0.0

    componentes_validos = [
        resultado["componentes_match"]
        for resultado in resultados
        if resultado["status"] == "OK"
    ]

    if componentes_validos:

        componentes_match = {
            "competencias": round(
                sum(
                    item["competencias"]
                    for item in componentes_validos
                )
                /
                len(componentes_validos),
                2
            ),
            "semantica": round(
                sum(
                    item["semantica"]
                    for item in componentes_validos
                )
                /
                len(componentes_validos),
                2
            ),
            "textual": round(
                sum(
                    item["textual"]
                    for item in componentes_validos
                )
                /
                len(componentes_validos),
                2
            )
        }

    else:

        componentes_match = {
            "competencias": 0.0,
            "semantica": 0.0,
            "textual": 0.0
        }

    # ========================================================
    # RESULTADO FINAL
    # ========================================================

    resultado_final = {

        # ----------------------------------------------------
        # RESULTADO GERAL
        # ----------------------------------------------------

        "match_medio": round(
            match_medio,
            2
        ),

        "score_medio": round(
            score_medio,
            4
        ),

        "componentes_match": componentes_match,

        # ----------------------------------------------------
        # COMPETÊNCIAS GERAIS
        # ----------------------------------------------------

        "competencias": {

            "cv": (
                skill_analysis[
                    "competencias_cv"
                ]
            ),

            "vaga": (
                skill_analysis[
                    "competencias_vaga"
                ]
            ),

            "em_comum": (
                skill_analysis[
                    "competencias_em_comum"
                ]
            ),

            "vaga_nao_encontradas": (
                skill_analysis[
                    "competencias_vaga_nao_encontradas"
                ]
            ),

            "cv_nao_exigidas": (
                skill_analysis[
                    "competencias_cv_nao_exigidas"
                ]
            ),

            "percentual": (
                skill_analysis[
                    "percentual_competencias"
                ]
            )
        },

        # ----------------------------------------------------
        # MODELOS
        # ----------------------------------------------------

        "quantidade_modelos": len(
            MODELS
        ),

        "modelos_executados": len(
            scores_validos
        ),

        "resultados": resultados,

        # ----------------------------------------------------
        # TEMPO
        # ----------------------------------------------------

        "tempo_total": round(
            tempo_total,
            4
        )
    }

    # ========================================================
    # LOG FINAL
    # ========================================================

    print()
    print("#" * 80)
    print("# RESULTADO FINAL")
    print("#" * 80)

    print()

    for resultado in resultados:

        if resultado["status"] == "OK":

            print(
                f"{resultado['modelo']}: "
                f"{resultado['score']:.4f} "
                f"({resultado['match']:.2f}%)"
            )

        else:

            print(
                f"{resultado['modelo']}: ERRO"
            )

    print()

    print(
        f"Match médio: "
        f"{match_medio:.2f}%"
    )

    print(
        f"Competências em comum: "
        f"{len(skill_analysis['competencias_em_comum'])}"
    )

    print(
        f"Percentual de competências: "
        f"{skill_analysis['percentual_competencias']:.2f}%"
    )

    print(
        f"Tempo total: "
        f"{tempo_total:.4f}s"
    )

    print()

    return resultado_final
