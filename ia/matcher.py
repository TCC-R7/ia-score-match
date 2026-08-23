import re
import unicodedata

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    SentenceTransformer = None
    cosine_similarity = None

model = None


def get_model():
    global model
    if model is None and SentenceTransformer is not None:
        try:
            model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        except Exception:
            model = None
    return model

STOPWORDS = {
    'o', 'a', 'os', 'as', 'um', 'uma', 'uns', 'umas',
    'em', 'de', 'do', 'da', 'dos', 'das', 'com', 'para',
    'por', 'e', 'ou', 'que', 'se', 'no', 'na', 'nos', 'nas',
    'como', 'entre', 'além', 'sem', 'sobre', 'mais', 'tambem',
    'experiencia', 'experiência', 'vaga', 'curriculo', 'currículo',
    'perfil', 'senior', 'pleno', 'junior', 'júnior',
    'desenvolvedor', 'developer', 'engenheiro', 'engineer',
    'profissional', 'especialista', 'analista', 'programador',
}

SYNONYMS = {
    'developer': 'desenvolvedor',
    'engenheiro': 'engenheiro',
    'engineer': 'engenheiro',
    'front': 'front-end',
    'frontend': 'front-end',
    'back': 'back-end',
    'backend': 'back-end',
    'fullstack': 'full-stack',
    'reactjs': 'react',
    'python3': 'python',
    'javascript': 'js',
    'typescript': 'ts',
}


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_keyword(word):
    return SYNONYMS.get(word, word)


def extract_keywords(text):
    text = normalize_text(text)
    keywords = set()
    for word in text.split():
        if len(word) <= 2:
            continue
        word = normalize_keyword(word)
        if word in STOPWORDS:
            continue
        keywords.add(word)
    return keywords


def jaccard_similarity(a, b):
    if not a or not b:
        return 0.0
    intersection = a & b
    union = a | b
    return float(len(intersection) / len(union))


def score_text_similarity(cv_norm, vaga_norm, cv_keywords, vaga_keywords):
    keyword_score = jaccard_similarity(cv_keywords, vaga_keywords)

    if not cv_norm or not vaga_norm:
        return keyword_score

    if cv_norm == vaga_norm:
        return 1.0

    if cv_norm in vaga_norm or vaga_norm in cv_norm:
        return 0.95

    return keyword_score


def calcular_match(cv, vaga):
    cv_norm = normalize_text(cv)
    vaga_norm = normalize_text(vaga)

    cv_keywords = extract_keywords(cv_norm)
    vaga_keywords = extract_keywords(vaga_norm)
    keyword_score = score_text_similarity(cv_norm, vaga_norm, cv_keywords, vaga_keywords)

    common_skills = sorted(cv_keywords & vaga_keywords)
    overlap_ratio = 0.0
    if cv_keywords or vaga_keywords:
        overlap_ratio = jaccard_similarity(cv_keywords, vaga_keywords)

    active_model = get_model()
    embedding_score = 0.0

    if active_model is not None and cosine_similarity is not None:
        try:
            emb_cv = active_model.encode(cv_norm)
            emb_vaga = active_model.encode(vaga_norm)
            embedding_score = float(cosine_similarity([emb_cv], [emb_vaga])[0][0])
        except Exception:
            embedding_score = 0.0

    if keyword_score >= 0.95:
        final_score = 0.95 + 0.04 * embedding_score
    elif overlap_ratio >= 0.5:
        final_score = 0.7 + 0.2 * overlap_ratio + 0.1 * embedding_score
    else:
        final_score = 0.3 + 0.5 * overlap_ratio + 0.2 * embedding_score

    final_score = min(1.0, max(0.0, final_score))

    return {
        'pontuacao_match': final_score,
        'pontuacao_embeddings': embedding_score,
        'pontuacao_palavras_chave': keyword_score,
        'habilidades_comuns': common_skills
    }
