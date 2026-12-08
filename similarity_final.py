import re
import numpy as np
from collections import Counter
from functools import lru_cache
from rapidfuzz.distance import Levenshtein
from numeric_normalisation_final import extract_numeric_values, convert_numeric_value

#=========================
# Similarity measures
#=========================

def normalise_text_msm(text):

    if text is None:
        return ""

    text = str(text).lower()

    # Remove comma's, slashes and white spaces (MSM)
    text = re.sub(r"[,/\s]", "", text)

    return text


@lru_cache(maxsize=100000)
def extract_qgrams(text, q=3):

    if not text:
        return Counter()

    dummy_characters = "#" * (q-1)
    text = dummy_characters + text + dummy_characters

    qgrams = []
    for i in range(len(text) - q + 1):
        qgrams.append(text[i:i+q])

    return Counter(qgrams)


@lru_cache(maxsize=100000)
def qgram_similarity(text_i, text_j, q=3):

    text_i = normalise_text_msm(text_i)
    text_j = normalise_text_msm(text_j)
    qgrams_i = extract_qgrams(text_i, q)
    qgrams_j = extract_qgrams(text_j, q)
    n_i = sum(qgrams_i.values())
    n_j = sum(qgrams_j.values())

    if n_i + n_j ==0:
        return 0.0

    all_qgrams = set(qgrams_i | qgrams_j)
    qgram_distance = sum(abs(qgrams_i[g] - qgrams_j[g]) for g in all_qgrams)

    similarity = (n_i + n_j - qgram_distance) / (n_i + n_j)

    return similarity


@lru_cache(maxsize=100000)
def levenshtein_similarity(text_i, text_j):

    if not text_i and not text_j:
        return 1.0

    absolute_distance = Levenshtein.distance(text_i, text_j)
    normalised_distance = absolute_distance / max(len(text_i), len(text_j))

    similarity_levenshtein = 1 - normalised_distance

    return similarity_levenshtein


def average_levenshtein_similarity(words_i, words_j):

    if not words_i or not words_j:
        return 0.0

    weighted_similarity = 0.0
    total_weight = 0.0

    for word_i in words_i:
        for word_j in words_j:

            similarity_levenshtein = levenshtein_similarity(word_i, word_j)
            weight = len(word_i) + len(word_j)

            weighted_similarity += similarity_levenshtein * weight
            total_weight += weight

    return weighted_similarity / total_weight


def compare_title_model_words(word_i, word_j, threshold=0.5):

    # Extract numeric characters
    numeric_i = "".join(re.findall(r"\d", word_i))
    numeric_j = "".join(re.findall(r"\d", word_j))

    # Extract non-numeric characters
    non_numeric_i = re.sub(r"\d", "", word_i)
    non_numeric_j = re.sub(r"\d", "", word_j)

    distance = 1 - levenshtein_similarity(non_numeric_i, non_numeric_j)
    approximately_equal = distance < threshold
    same_numeric = (numeric_i == numeric_j)

    return approximately_equal, same_numeric


def average_model_word_similarity(model_words_i, model_words_j, threshold=0.5):

    weighted_similarity = 0.0
    total_weight = 0.0

    for word_i in model_words_i:
        for word_j in model_words_j:

            approximately_equal, same_numeric = compare_title_model_words(word_i, word_j, threshold)

            if approximately_equal and same_numeric:
                similarity = levenshtein_similarity(word_i, word_j)
                weight = len(word_i) + len(word_j)
                weighted_similarity += similarity * weight
                total_weight += weight

    if total_weight == 0:
        return 0.0

    return weighted_similarity / total_weight


@lru_cache(maxsize=100000)
def numeric_token(text):

    text = str(text).strip().lower()
    values = extract_numeric_values(text)

    if values:
        value, unit = values[0]
        value, category = convert_numeric_value(value, unit)
        if not category:
            category = "unitless"

        return category, (value,)

    # Extract composite dimensions
    match = re.fullmatch(r"(\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)+)cm", text)

    if match:
        dimensions = match[1].split("x")
        numerical_dimensions = []
        for dimension in dimensions:
            numerical_dimensions.append(float(dimension))

        numerical_dimensions = tuple(sorted(numerical_dimensions))

        return "dimensions", numerical_dimensions

    return None


def numeric_similarity(a, b):

    if a is None or b is None:
        return None

    first_category, first_values = a
    second_category, second_values = b

    if first_category != second_category:
        return None

    if len(first_values) != len(second_values):
        return None

    if first_category == "unitless":

        return float(first_values == second_values)

    similarities = []

    for first_value, second_value in zip(first_values, second_values):
        absolute_difference = abs(first_value - second_value)
        reference_value = max(abs(first_value), abs(second_value), 1e-12)
        relative_difference = (absolute_difference / reference_value)
        similarity = max(0.0, 1 - relative_difference)
        similarities.append(similarity)

    return float(np.mean(similarities))


@lru_cache(maxsize=100000)
def value_similarity(a, b):

    first_token = numeric_token(a)
    second_token = numeric_token(b)

    similarity = numeric_similarity(first_token, second_token)

    if similarity is None:
        return qgram_similarity(a, b)

    return similarity


def category_similarity(a, b):

    first_words = sorted(a, key=repr)
    second_words = sorted(b, key=repr)

    category_weights = {
        "model": 4.0,
        "measurement": 1.0,
        "unitless": 1.0,
        "other": 1.0
    }

    matches = []

    for i, (first_category, first_value) in enumerate(first_words):
        for j, (second_category, second_value) in enumerate(second_words):
            if first_category != second_category:
                continue
            if first_category in ("measurement", "unitless"):
                similarity = numeric_similarity(first_value, second_value)
            else:
                similarity = float(first_value == second_value)
            if similarity is None:
                continue
            if similarity <= 0:
                continue

            weighted_similarity = (similarity * category_weights[first_category])
            matches.append((weighted_similarity, i, j))

    # Greedy one-to-one matching
    matches = sorted(matches, key=lambda match: (-match[0], match[1], match[2]))
    used_first = set()
    used_second = set()
    intersection = 0.0

    for similarity, i, j in matches:
        if i not in used_first and j not in used_second:
            intersection += similarity
            used_first.add(i)
            used_second.add(j)

    # Weighted soft Jaccard
    total_weight = 0.0

    for category, value in first_words + second_words:
        total_weight += category_weights[category]

    union = total_weight - intersection
    
    if not union:
        return 0.0

    return intersection / union