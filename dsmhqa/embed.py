from sentence_transformers import SentenceTransformer

_cache = {}


def embed(texts, model="sentence-transformers/all-MiniLM-L6-v2", batch_size=256):
    if model not in _cache:
        _cache[model] = SentenceTransformer(model)
    return _cache[model].encode(list(texts), batch_size=batch_size,
                                normalize_embeddings=True, show_progress_bar=False)
