import pickle
from pathlib import Path
from collections import Counter

import numpy as np
import scipy
import rapidfuzz

from tqdm.auto import tqdm

import cache_final
import pairwise_features_final
import similarity_final
import numeric_normalisation_final
import tv_brands_final

from tv_brands_final import extract_brand

from similarity_final import (
    qgram_similarity,
    category_similarity,
    value_similarity
)

from pairwise_features_final import (
    category_words,
    model_conflict
)

#=========================
# Cache identification
#=========================

def source_key():

    modules = (cache_final, pairwise_features_final, similarity_final, numeric_normalisation_final,
               tv_brands_final)

    source_files = []

    for module in modules:
        source_files.append(Path(module.__file__).read_bytes())

    current_source = Path(__file__).read_bytes()

    return cache_final.fingerprint(
        np.__version__,
        scipy.__version__,
        rapidfuzz.__version__,
        *source_files,
        current_source
    )

#=========================
# Candidate pair filtering
#=========================

# Exclude products from the same shop or different brands
def eligible(pair, shops, brands):

    i, j = pair

    if shops[i] and shops[j]:
        if shops[i] == shops[j]:
            return False

    if brands[i] is not None and brands[j] is not None:
        if brands[i] != brands[j]:
            return False

    return True


# Sort candidate pairs and remove duplicates
def canonical(pairs):

    unique_pairs = set()

    for i, j in pairs:
        if i != j:
            first = min(int(i), int(j))
            second = max(int(i), int(j))
            unique_pairs.add((first, second))

    return sorted(unique_pairs)


def prepare_candidate_pairs(products, candidates):

    shops = []
    brands = []

    for product in products:
        shop = str(product.get("shop") or "").strip().lower()
        shops.append(shop)

        brands.append(extract_brand(product))

    candidate_sets = {}

    for r, pairs in candidates.items():
        candidate_sets[int(r)] = canonical(pairs)

    candidate_union = set()

    for pairs in candidate_sets.values():
        candidate_union.update(pairs)

    candidate_union = sorted(candidate_union)

    for i, j in candidate_union:
        if i < 0 or j >= len(products):
            raise ValueError("Invalid local pair indices")

    eligible_pairs = []

    for pair in candidate_union:
        if eligible(pair, shops, brands):
            eligible_pairs.append(pair)

    pair_lookup = {}

    for position, pair in enumerate(eligible_pairs):
        pair_lookup[pair] = position

    rows = {}

    for r, pairs in candidate_sets.items():
        row_indices = []
        for pair in pairs:
            if pair in pair_lookup:
                row_indices.append(pair_lookup[pair])

        rows[r] = np.asarray(row_indices, dtype=np.int32)

    return candidate_sets, eligible_pairs, rows, brands, shops

#=========================
# Product feature 
# preparation
#=========================

# Extract feature maps and feature keys
def prepare_product_features(products):

    features = []
    keys = []

    for product in products:
        feature_map = product.get("featuresMap") or {}
        features.append(feature_map)
        keys.append(tuple(feature_map))

    return features, keys


# Extract model words from feature values
def prepare_feature_words(features, keys, extraction_function):

    product_words = []

    for feature_map, product_keys in zip(features, keys):
        feature_words = []
        for key in product_keys:
            value = str(feature_map[key])
            words = extraction_function(value)
            feature_words.append(words)
        product_words.append(feature_words)

    return product_words


# Count model word occurrences
def count_feature_words(feature_words):

    word_counts = Counter()

    for words in feature_words:
        word_counts.update(words)

    return word_counts


# Remove model words belonging to matched features
def remove_matched_words(word_counts, matched_words):

    for word in matched_words:
        word_counts[word] -= 1
        if word_counts[word] == 0:
            del word_counts[word]


#=========================
# Unmatched model words
#=========================

# Compute the original HSM similarity
def hsm_similarity(first_counts, second_counts):

    first_words = first_counts.keys()
    second_words = second_counts.keys()
    intersection = first_words & second_words
    union = first_words | second_words

    if not union:
        return 0.0

    return len(intersection) / len(union)

#=========================
# Base pairwise features
#=========================

def compute_base_states(i, j, features, keys, words):

    first_counts = count_feature_words(words[i])
    second_counts = count_feature_words(words[j])

    thresholds = [np.inf]
    states = [(0.0, 0.0, hsm_similarity(first_counts, second_counts))]
    total = 0.0
    weight = 0.0

    matches = (pairwise_features_final.precompute_greedy_matches(keys[i], keys[j]))

    for num_matches, (first, second, similarity) in enumerate(matches, start=1):
        first_key = keys[i][first]
        second_key = keys[j][second]
        first_value = features[i][first_key]
        second_value = features[j][second_key]

        total += similarity * qgram_similarity(first_value, second_value)
        weight += similarity

        remove_matched_words(first_counts, words[i][first])
        remove_matched_words(second_counts, words[j][second])

        kv_similarity = total / weight
        key_ratio = num_matches / max(1, min(len(keys[i]), len(keys[j])))

        hsm = hsm_similarity(first_counts, second_counts)

        thresholds.append(similarity)
        states.append((kv_similarity, key_ratio, hsm))

    return thresholds, states

    
#=========================
# Base feature cache
#=========================

def build_cache(products, candidates, path, use_cache=True):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    candidate_sets, pairs, rows, brands, shops = (prepare_candidate_pairs(products, candidates))

    cache_input = pickle.dumps((products, candidate_sets, brands, shops), protocol=4)
    fingerprint = cache_final.fingerprint(cache_input, source_key())
    cached = cache_final.load_cache(path, fingerprint, use_cache)

    if cached is not None:
        cached["fingerprint"] = np.array(fingerprint)

        return cached, rows

    # Prepare product features
    features, keys = prepare_product_features(products)

    words = prepare_feature_words(features, keys, pairwise_features_final.extract_value_model_words)

    titles = []
    offsets = [0]
    thresholds = []
    states = []

    # Compute pairwise features
    for i, j in tqdm(pairs, desc="Build pair cache", leave=False):

        first_title = products[i].get("title") or ""
        second_title = products[j].get("title") or ""

        title_components = (pairwise_features_final.precompute_title_components(first_title,
                                                                                second_title,
                                                                                0.5)
                           )
        titles.append(title_components)

        pair_thresholds, pair_states = compute_base_states(i, j, features, keys, words)
        thresholds.extend(pair_thresholds)
        states.extend(pair_states)
        offsets.append(len(states))


    data = {
        "fingerprint": np.array(fingerprint),
        "pairs": np.asarray(pairs, dtype=np.int32).reshape(-1, 2),
        "titles": np.asarray(titles, dtype=np.float64).reshape(-1, 5),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "thresholds": np.asarray(thresholds, dtype=np.float64),
        "states": np.asarray(states, dtype=np.float64).reshape(-1, 3)
    }

    cache_final.save_cache(
        path,
        fingerprint,
        pairs=data["pairs"],
        titles=data["titles"],
        offsets=data["offsets"],
        thresholds=data["thresholds"],
        states=data["states"]
    )

    return data, rows


#=========================
# Extended pairwise 
# features
#=========================

# Compute numerical KV and category-aware HSM states
def compute_extended_states(i, j, features, keys, words):

    first_counts = count_feature_words(words[i])
    second_counts = count_feature_words(words[j])

    states = [(0.0, category_similarity(first_counts.keys(), second_counts.keys()))]
    total = 0.0
    weight = 0.0

    matches = (pairwise_features_final.precompute_greedy_matches(keys[i], keys[j]))

    for first, second, similarity in matches:
        first_key = keys[i][first]
        second_key = keys[j][second]
        first_value = str(features[i][first_key])
        second_value = str(features[j][second_key])
        total += similarity * value_similarity(first_value, second_value)
        weight += similarity

        remove_matched_words(first_counts, words[i][first])
        remove_matched_words(second_counts, words[j][second])

        numeric_kv = total / weight
        category_hsm = category_similarity(first_counts.keys(), second_counts.keys())
        states.append((numeric_kv, category_hsm))

    return states


#=========================
# Extended feature cache
#=========================

def build_variant_cache(products, data, path, use_cache=True):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fingerprint = cache_final.fingerprint(str(data["fingerprint"]), source_key())
    cached = cache_final.load_cache(path, fingerprint, use_cache)

    if cached is not None:
        cached["fingerprint"] = np.array(fingerprint)

        return cached

    # Prepare product features
    features, keys = prepare_product_features(products)
    words = prepare_feature_words(features, keys, category_words)

    titles = []

    for product in products:
        title = product.get("title") or ""
        titles.append(category_words(title))

    states = []
    title_scores = []
    conflicts = []

    for i, j in tqdm(data["pairs"], desc="Extension cache"):
        title_similarity = category_similarity(titles[i], titles[j])
        title_scores.append(title_similarity)

        conflict = model_conflict(titles[i], titles[j])
        conflicts.append(conflict)

        pair_states = compute_extended_states(i, j, features, keys, words)
        states.extend(pair_states)

        assert len(states) == data["offsets"][len(title_scores)]

    extra = {
        "fingerprint": np.array(fingerprint),
        "states": np.asarray(states, dtype=float).reshape(-1, 2),
        "title": np.asarray(title_scores),
        "conflict": np.asarray(conflicts, dtype=bool)
    }

    cache_final.save_cache(
        path,
        fingerprint,
        states=extra["states"],
        title=extra["title"],
        conflict=extra["conflict"]
    )

    return extra

#=========================
# Threshold-dependent 
# states
#=========================

def state_indices(data, ids, gamma):

    ids = np.asarray(ids, dtype=np.int64)
    offsets = data["offsets"]
    thresholds = data["thresholds"]

    lower = offsets[ids].copy()
    upper = offsets[ids + 1].copy()

    while np.any(lower < upper):
        active = np.flatnonzero(lower < upper)
        middle = (lower[active] + upper[active]) // 2
        accepted = thresholds[middle] > gamma

        lower[active[accepted]] = (middle[accepted] + 1)
        upper[active[~accepted]] = (middle[~accepted])

    return lower - 1

#=========================
# XGBoost feature matrix
#=========================

def features(dataset, key_matching_threshold, ids):

    data = dataset["data"]
    extra = dataset["extra"]
    ids = np.asarray(ids, dtype=np.int64)

    selected_states = state_indices(data, ids, key_matching_threshold)

    original_title = data["titles"][ids]
    category_title = extra["title"][ids]
    conflicts = extra["conflict"][ids]

    original_states = data["states"][selected_states]
    extended_states = extra["states"][selected_states]

    additional = dataset["additional"][ids]

    feature_matrix = np.column_stack([
        original_title,
        category_title,
        conflicts,
        original_states,
        extended_states,
        additional
    ])

    return feature_matrix.astype(np.float32)

#=========================
# XGBoost feature names
#=========================

feature_names = [
    "title_cosine",
    "title_conflict",
    "title_matching",
    "title_levenshtein",
    "title_model_words",
    "category_title",
    "model_conflict",
    "kv",
    "key_ratio",
    "hsm",
    "numeric_kv",
    "category_hsm",
    "exact_model_agreement",
    "partial_model_agreement",
    "model_similarity",
    "both_models_available",
    "one_model_available",
    "weighted_jaccard"
]