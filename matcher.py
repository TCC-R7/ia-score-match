import re
import unicodedata
import os

os.environ["HF_HOME"] = "/tmp/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/huggingface"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/tmp/huggingface"

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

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

    text = ''.join(
        ch for ch in text
        if not unicodedata.combining(ch)
    )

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


def calcular_match(cv, vaga):

    cv_norm = normalize_text(cv)
    vaga_norm = normalize_text(vaga)

    emb_cv = model.encode(cv_norm)
    emb_vaga = model.encode(vaga_norm)

    embedding_score = float(
        cosine_similarity([emb_cv], [emb_vaga])[0][0]
    )

    cv_keywords = extract_keywords(cv_norm)
    vaga_keywords = extract_keywords(vaga_norm)

    keyword_score = jaccard_similarity(
        cv_keywords,
        vaga_keywords
    )

    common_skills = sorted(
        cv_keywords & vaga_keywords
    )

    final_score = (
        0.7 * embedding_score +
        0.3 * keyword_score
    )

    return {
        'pontuacao_match': final_score,
        'pontuacao_embeddings': embedding_score,
        'pontuacao_palavras_chave': keyword_score,
        'habilidades_comuns': common_skills
    }