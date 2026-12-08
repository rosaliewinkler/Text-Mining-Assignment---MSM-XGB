import re
import numpy as np
from functools import lru_cache
from difflib import SequenceMatcher
from numeric_normalisation_final import is_model_number, normalise_model_number
from similarity_final import (qgram_similarity, levenshtein_similarity, average_levenshtein_similarity, compare_title_model_words, average_model_word_similarity, numeric_token)

#=========================
# Pairwise components
#=========================

@lru_cache(maxsize=10000)
def precompute_key_similarities(keys_i, keys_j):

    possible_matches = []

    for index_i, key_i in enumerate(keys_i):
        for index_j, key_j in enumerate(keys_j):
            similarity = qgram_similarity(key_i, key_j)
            possible_matches.append((index_i, index_j, similarity))

    possible_matches.sort(key=lambda x: (-x[2], x[0], x[1]))

    return tuple(possible_matches)


@lru_cache(maxsize=30000)
def precompute_greedy_matches(keys_i, keys_j):

    possible_matches = precompute_key_similarities(keys_i, keys_j)

    matched_i = set()
    matched_j = set()
    matches = []

    for index_i, index_j, similarity in possible_matches:
        if similarity <= 0.0:
            break

        if (index_i not in matched_i and index_j not in matched_j):
            matches.append((index_i, index_j, similarity))
            matched_i.add(index_i)
            matched_j.add(index_j)

    return tuple(matches)


@lru_cache(maxsize=100000)
def extract_value_model_words(value):

    words = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", str(value))

    return frozenset(word for word in words if (any(c.isdigit() for c in word) 
                                                and any(c.isalpha() for c in word))
                    )


@lru_cache(maxsize=10000)
def clean_title(title):

    title = str(title or "")

    # Replace common words with spaces (TMWM)
    title = re.sub(r"\b(and|or)\b", " ", title)
    # Replace punctuation with spaces (TMWM)
    title = re.sub(r"[&/]", " ", title)
    # Remove commas (MSM)
    title = title.replace(",", "")
    # Remove unnecessary whitespace
    title = re.sub(r"\s+", " ", title).strip()

    return title


def cosine_similarity_titles(title_i, title_j):

    words_i = set(clean_title(title_i).split())
    words_j = set(clean_title(title_j).split())

    if not words_i or not words_j:
        return 0.0

    cosine_similarity = len(words_i & words_j) / ((len(words_i) * len(words_j)) ** 0.5)

    return cosine_similarity


@lru_cache(maxsize=10000)
def extract_title_model_words(title):

    title = clean_title(title)
    words = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", title)
    model_words_title = set()

    for word in words:
        if (any(character.isdigit() for character in word) and 
            any(character.isalpha() for character in word)):
            model_words_title.add(word)

    return frozenset(model_words_title)

    
@lru_cache(maxsize=300000)
def precompute_title_components(title_i, title_j, model_word_threshold=0.5):

    cosine_sim = cosine_similarity_titles(title_i, title_j)

    model_words_i = extract_title_model_words(title_i)
    model_words_j = extract_title_model_words(title_j)
    matching_model_words = False

    for word_i in model_words_i:
        for word_j in model_words_j:
            approximately_equal, same_numeric = (compare_title_model_words(word_i, word_j,
                                                                           model_word_threshold)
                                                )

            if approximately_equal and not same_numeric:
                return (cosine_sim, True, False, 0.0, 0.0)

            if approximately_equal and same_numeric:
                matching_model_words = True

    # Average Levenshtein similarity
    words_i = set(clean_title(title_i).split())
    words_j = set(clean_title(title_j).split())

    avg_lv_similarity = average_levenshtein_similarity(words_i, words_j)

    # Model word similarity
    model_word_sim = 0.0
    if matching_model_words:
        model_word_sim = average_model_word_similarity(model_words_i, model_words_j, model_word_threshold)

    return (cosine_sim, False, matching_model_words, avg_lv_similarity, model_word_sim)


@lru_cache(maxsize=100000)
def category_words(text):
    
    tokens = re.findall(r'[a-z0-9]+(?:[.x-][a-z0-9]+)*%?', str(text).lower())
    words = set()
    
    for token in tokens:
        number = numeric_token(token)
        if number is not None:
            words.add(('unitless' if number[0]=='unitless' else 'measurement', number))
        elif is_model_number(token):
            words.add(('model', normalise_model_number(token)))
        elif any(c.isdigit() for c in token) and any(c.isalpha() for c in token):
            words.add(('other', token))
            
    return frozenset(words)


def model_conflict(a, b):

    first_models = set()
    second_models = set()

    for category, word in a:
        if category == "model":
            first_models.add(word)
            
    for category, word in b:
        if category == "model":
            second_models.add(word)

    if not first_models or not second_models:
        return False

    if first_models & second_models:
        return False

    for first_model in first_models:
        for second_model in second_models:
            comparison = compare_title_model_words(first_model, second_model, 0.5)

            if comparison == (True, False):
                return True

    return False


#=========================
# Additional XGBoost 
# features
#=========================

def additional_features(pairs, model_sets, scores):

    additional = []

    for i, j in pairs:
        first_models = model_sets[i]
        second_models = model_sets[j]

        exact_agreement = bool(first_models & second_models)

        partial_agreement = False
        model_similarity = 0.0

        for first_model in first_models:
            for second_model in second_models:

                prefix_match = (first_model.startswith(second_model) 
                                or second_model.startswith(first_model)
                               )

                different_models = (first_model != second_model)
                sufficient_length = (min(len(first_model), len(second_model)) >= 5)
                if prefix_match and different_models and sufficient_length:
                    partial_agreement = True

                # Compute sequence similarity between model numbers
                similarity = SequenceMatcher(None, first_model, second_model, autojunk=False).ratio()

                # Keep the highest model number similarity
                model_similarity = max(model_similarity, similarity)

        both_models_available = (bool(first_models) and bool(second_models))
        one_model_available = (bool(first_models) != bool(second_models))

        weighted_jaccard = scores[i, j]

        additional.append([
            exact_agreement,
            partial_agreement,
            model_similarity,
            both_models_available,
            one_model_available,
            weighted_jaccard
        ])

    return np.asarray(additional, dtype=np.float32).reshape(-1, 6)
