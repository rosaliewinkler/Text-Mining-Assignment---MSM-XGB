import numpy as np
import feature_cache_final
import clustering_final

#=========================
# Extended MSM similarity
#=========================

def similarities(dataset, r, params):

    ids = dataset['rows'][r]
    data = dataset['data']
    extra = dataset['extra']

    alpha = params['alpha']
    beta = params['beta']
    gamma = params['gamma']
    mu = params['mu']
    cosine_weight = params['cosine_weight']
    model_word_weight = params['model_word_weight']
    conflict_strength = params['conflict_strength']

    # Retrieve the matching state for the selected threshold
    states = feature_cache_final.state_indices(data, ids, gamma)
    kv, key_ratio, hsm = data['states'][states].T

    cosine, title_conflict, _, levenshtein, _ = data['titles'][ids].T

    # Category-aware title model-word similarity
    model_similarity = extra['title'][ids]
    matching = model_similarity > 0

    title_similarity = (cosine_weight * cosine + (1 - cosine_weight) * levenshtein)

    title_similarity = np.where(matching, model_word_weight * model_similarity
                                + (1 - model_word_weight) * title_similarity,
                                title_similarity)

    # Keep original TMWM decision order
    title_similarity = np.where(title_conflict.astype(bool) | (title_similarity <= beta),
                                -1.0,
                                title_similarity)
    title_similarity = np.where(cosine > alpha, 1.0, title_similarity)

    # Combine matched and unmatched feature information
    base_similarity = key_ratio * kv + (1 - key_ratio) * hsm

    similarity = np.where(title_similarity == -1, base_similarity, 
                          (1 - mu) * base_similarity + mu * title_similarity)

    # Apply the soft model-number conflict penalty
    similarity = similarity * (1 - conflict_strength * extra['conflict'][ids])

    return similarity


#=========================
# Distances and clustering
#=========================

def distances(dataset, r, params):

    return 1 - similarities(dataset, r, params)


def history(dataset, r, params):

    pairs = dataset['data']['pairs'][dataset['rows'][r]]
    values = distances(dataset, r, params)

    return clustering_final.history_from_distances(len(dataset['indices']), pairs, values)
