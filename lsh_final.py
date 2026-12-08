import numpy as np
from itertools import combinations


#=========================
# LSH threshold
#=========================

def calculate_lsh_threshold(num_bands, num_rows_per_band):

    if num_bands < 1 or num_rows_per_band < 1:
        raise ValueError("num_bands and/or num_rows_per_band should be positive")

    lsh_threshold = (1 / num_bands) ** (1 / num_rows_per_band)

    return lsh_threshold


#=========================
# Generate candidate
# pairs
#=========================

def lsh_candidate_pairs(signature_matrix, num_rows_per_band, p=None):

    num_hashes, num_products = signature_matrix.shape

    if num_rows_per_band < 1 or num_rows_per_band > num_hashes:
        raise ValueError("num_rows_per_band should be between 1 and num_hashes")

    num_bands = num_hashes // num_rows_per_band

    if p is None:
        valid_products = np.arange(num_products)
    else:
        valid_products = np.where(~np.all(signature_matrix == p, axis=0))[0]

    candidate_pairs = set()

    for band_index in range(num_bands):
        band_start = band_index * num_rows_per_band
        band_end = min(band_start + num_rows_per_band, num_hashes)
        current_band = signature_matrix[band_start:band_end, :]

        buckets = {}

        for product_index in valid_products:
            band_signature = tuple(current_band[:, product_index])
            if band_signature not in buckets:
                buckets[band_signature] = []
            buckets[band_signature].append(int(product_index))

        for products in buckets.values():
            if len(products) > 1:
                candidate_pairs.update(combinations(products, 2))

    return candidate_pairs

#=========================
# Fraction of comparisons
#=========================

def fraction_of_comparisons(candidate_pairs, num_products):

    if num_products < 2:
        return 0.0

    total_pairs = num_products * (num_products - 1) // 2

    return len(candidate_pairs) / total_pairs



#=========================
# Rows per band grid
#=========================

def choose_rows(num_hashes):

    if num_hashes < 1:
        raise ValueError("num_hashes must be positive")

    row_options = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                   12, 15, 20, 30, 40, 50, 75, 100, 200, 300, 500]

    rows = {r for r in row_options if r <= num_hashes}
    rows.add(num_hashes)

    return sorted(rows, reverse=True)


#=========================
# Collision probability
#=========================

def collision_probability(similarities, num_hashes, r):

    num_bands = num_hashes // r
    with np.errstate(divide="ignore"):
        return -np.expm1(num_bands * np.log1p(-np.clip(similarities, 0, 1)**r))
