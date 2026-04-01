from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-mpnet-base-v2')

def calcular_match(cv, vaga):
    emb_cv = model.encode(cv)
    emb_vaga = model.encode(vaga)
    return float(cosine_similarity([emb_cv], [emb_vaga])[0][0])