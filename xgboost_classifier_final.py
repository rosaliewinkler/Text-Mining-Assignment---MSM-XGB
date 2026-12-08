import numpy as np
from xgboost import XGBClassifier
import feature_cache_final
import clustering_final

#=========================
# Pairwise training labels
#=========================

def labels_for(dataset):

    pairs = dataset["data"]["pairs"]
    truth = dataset["truth"]

    labels = [tuple(pair) in truth for pair in pairs]

    return np.asarray(labels, dtype=np.int32)


def sufficient(y, ids, min_class_count=10):

    if len(ids) < 2 * min_class_count:
        return False

    counts = np.bincount(y[ids], minlength=2)

    return counts.min() >= min_class_count


#=========================
# Classifier training
#=========================

def classifier(params, seed, threads=4):

    tree_params = {key: value for key, value in params.items() if key != 'key_matching_threshold'}

    return XGBClassifier(
        **tree_params,
        objective='binary:logistic',
        eval_metric='logloss',
        tree_method='hist',
        n_jobs=threads,
        random_state=seed,
        scale_pos_weight=1.0
    )


def fit_classifier(dataset, ids, params, seed, threads=4):

    y = labels_for(dataset)
    x = feature_cache_final.features(dataset, params['key_matching_threshold'], ids)
    model = classifier(params, seed, threads)
    model.fit(x, y[ids])

    return model


#=========================
# Probability predictions
#=========================

def probabilities_for(model, dataset, ids, params):

    probabilities = np.zeros(len(dataset['data']['pairs']), dtype=np.float64)

    if len(ids):
        x = feature_cache_final.features(dataset, params['key_matching_threshold'], ids)
        probabilities[ids] = model.predict_proba(x)[:, 1]

    return probabilities


#=========================
# Probability-based 
# clustering
#=========================

def history(dataset, r, probabilities, mask=None):

    ids = dataset['rows'][r]

    if mask is not None:
        ids = ids[mask[ids]]

    pairs = dataset['data']['pairs'][ids]
    distances = 1 - probabilities[ids]

    return clustering_final.history_from_distances(len(dataset['indices']), pairs, distances)
