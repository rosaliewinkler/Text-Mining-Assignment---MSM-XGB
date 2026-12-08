import numpy as np
from scipy.sparse import csc_matrix

#=========================
# Weighted MinHash (ICWS)
#=========================

def create_weighted_signature_matrix(binary_matrix, weights, num_hashes, seed, batch_size=32):

    # Prepare binary matrix
    matrix = csc_matrix(binary_matrix, dtype=float)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    num_features, num_products = matrix.shape
    weights = np.asarray(weights, dtype=float)

    # Check input
    if weights.shape != (num_features,):
        raise ValueError("Expected one weight per feature")

    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Expected finite positive weights")

    if np.any(matrix.data != 1):
        raise ValueError("Expected a binary matrix")

    if not 0 < num_features < 2**31:
        raise ValueError("Invalid vocabulary size")

    if num_hashes < 1 or batch_size < 1:
        raise ValueError("Invalid hash count or batch size")

    # Signature matrix
    rng = np.random.default_rng(seed)
    sentinel = -1
    signatures = np.full((num_hashes, num_products), sentinel, dtype=np.int64)
    log_weights = np.log(weights)
    active_products = np.flatnonzero(np.diff(matrix.indptr))

    # ICWS samples
    for start in range(0, num_hashes, batch_size):

        end = min(start + batch_size, num_hashes)
        num_batch_hashes = end - start
        shape = (num_batch_hashes, num_features)

        # Generate random variables for every hash and model word
        random_r = rng.gamma(2.0, 1.0, size=shape)
        random_c = rng.gamma(2.0, 1.0, size=shape)
        random_beta = rng.random(shape)

        # ICWS values
        t = np.floor(log_weights[None, :] / random_r + random_beta)

        if np.any(~np.isfinite(t) | (t < -2**31) | (t >= 2**31)):
            raise OverflowError("ICWS t outside signed 32-bit range")

        log_a = (np.log(random_c) - random_r * (t - random_beta + 1.0))
        t = t.astype(np.int64)

        batch_rows = np.arange(num_batch_hashes)

        # Select model words
        for product_index in active_products:
            feature_start = matrix.indptr[product_index]
            feature_end = matrix.indptr[product_index + 1]
            product_features = matrix.indices[feature_start:feature_end]

            product_priorities = log_a[:, product_features]
            minimum_positions = np.argmin(product_priorities, axis=1)
            selected_features = product_features[minimum_positions]
            selected_t = t[batch_rows, selected_features]

            encoded_features = (selected_features.astype(np.int64) << 32)
            encoded_t = selected_t & 0xffffffff
            signature_values = encoded_features | encoded_t
            signatures[start:end, product_index] = (signature_values)

    return signatures, sentinel