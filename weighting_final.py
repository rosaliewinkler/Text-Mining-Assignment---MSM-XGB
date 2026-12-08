import numpy as np
from sklearn.metrics import average_precision_score
from binary_vectors_final import fit_vocabulary

#=========================
# Fit category and 
# IDF weighting
#=========================

def fit_weighting(train_words, model_vocab):

    fitted = fit_vocabulary(train_words)
    document_frequency = fitted["document_frequency"]
    num_train = fitted["n_train"]

    idf = 1.0 + np.log((num_train + 1) / (document_frequency + 1))

    model_mask = np.array([word in model_vocab for word in fitted["vocabulary"]], dtype=bool)

    fitted["idf"] = idf
    fitted["model_mask"] = model_mask

    return fitted


def compute_weights(fitted, c_m=1.0):

    category_weights = np.where(fitted["model_mask"], c_m, 1.0)
    weights = category_weights * fitted["idf"] ** 1.0

    return weights
    

#=========================
# Exact weighted Jaccard 
# similarity
#=========================

def exact_scores(binary_matrix, weights):

    weighted = binary_matrix.multiply(weights[:, None])
    intersection = (weighted.T @ binary_matrix).toarray()
    mass = np.asarray(weighted.sum(axis=0)).ravel()

    union = mass[:, None] + mass[None, :] - intersection

    scores = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

    return scores


#=========================
# Training diagnostics
#=========================

def diagnostic(scores, truth):

    rows, columns = np.triu_indices(len(scores), 1)
    duplicate_mask = np.zeros(scores.shape, dtype=bool)

    for first, second in truth:
        duplicate_mask[first, second] = True

    labels = duplicate_mask[rows, columns]
    similarities = scores[rows, columns]

    order = np.argsort(-similarities, kind="stable")
    budget = max(1, int(0.01 * len(similarities)))
    cutoff = similarities[order[budget - 1]]

    above = similarities > cutoff
    tied = similarities == cutoff
    expected = labels[above].sum() + (budget - above.sum()) * labels[tied].mean()

    return {
        "AP": average_precision_score(labels, similarities),
        "PC_at_1pct": expected / max(1, labels.sum()),
        "duplicate_mean": similarities[labels].mean(),
        "nonduplicate_mean": similarities[~labels].mean()
    }


def evaluate_representation(binary_matrix, weights, truth):

    scores = exact_scores(binary_matrix, weights)
    
    return diagnostic(scores, truth)
