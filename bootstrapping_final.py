import numpy as np
from collections import Counter, defaultdict
from itertools import combinations

#=========================
# Product indexing
#=========================

def flatten_products(data):

    products, labels = [], []

    for model, records in data.items():
        for record in records:
            products.append({**{k: v for k, v in record.items() if k != "modelID"},
                             "product_id": len(products)
                            })
            labels.append(model)

    assert [p["product_id"] for p in products] == list(range(len(products)))

    return products, np.asarray(labels)


#=========================
# True duplicates
# (ModelID)
#=========================

def true_pairs(labels):

    groups = defaultdict(list)

    for i, label in enumerate(labels):
        groups[label].append(i)
        
    duplicate_pairs = set()

    for group in groups.values():
        for pair in combinations(group, 2):
            duplicate_pairs.add(pair)

    return duplicate_pairs


def prevalence(labels):

    num_products = len(labels)

    if num_products <= 1:
        return 0.

    model_counts = Counter(labels)

    num_duplicate_pairs = 0

    for count in model_counts.values():
        num_duplicate_pairs += count * (count - 1) / 2

    num_possible_pairs = num_products * (num_products - 1) / 2
    duplicate_prevalence = num_duplicate_pairs / num_possible_pairs

    return duplicate_prevalence


#=========================
# Outer bootstrap sampling
#=========================

def bootstrap(labels, seed, tolerance=.05, max_attempts=100000):

    rng = np.random.default_rng(seed)
    n = len(labels)
    target = prevalence(labels)

    for attempt in range(1, max_attempts + 1):
        draws = rng.integers(n, size=n)
        train = np.unique(draws)
        test = np.setdiff1d(np.arange(n), train)
        rates = [prevalence(labels[x]) for x in (train, test)]

        if all(abs(p - target) <= tolerance * target for p in rates):
            assert not np.intersect1d(train, test).size

            return dict(
                train=train,
                test=test,
                draws=draws,
                attempts=attempt,
                train_prevalence=rates[0],
                test_prevalence=rates[1]
            )


#=========================
# Internal XGBoost 
# validation
#=========================

def internal_split(dataset, labels, seed, validation_fraction=0.30):

    local_labels = labels[dataset["indices"]]
    groups = np.unique(local_labels)
    rng = np.random.default_rng(seed)

    pairs = dataset["data"]["pairs"]
    y = np.array([tuple(pair) in dataset["truth"] for pair in pairs])
    num_validation_groups = round(validation_fraction * len(groups))

    best = None

    # Generate and evaluate potential internal splits
    for _ in range(300):

        shuffled_groups = rng.permutation(groups)
        validation_groups = shuffled_groups[:num_validation_groups]
        validation_mask = np.isin(local_labels, validation_groups)

        fit_rows = ~validation_mask[pairs].any(axis=1)
        validation_rows = validation_mask[pairs].all(axis=1)
        fit_duplicates = y[fit_rows].sum()
        validation_duplicates = y[validation_rows].sum()

        # Require duplicate pairs in both sets
        if min(fit_duplicates, validation_duplicates) == 0:
            continue

        fit_nonduplicates = (~y[fit_rows]).sum()
        validation_nonduplicates = (~y[validation_rows]).sum()

        # Require nonduplicate pairs in both sets
        if min(fit_nonduplicates, validation_nonduplicates) == 0:
            continue

        product_fraction = validation_mask.mean()
        duplicate_fraction = (validation_duplicates / max(1, y.sum()))
        product_deviation = abs(product_fraction - validation_fraction)
        duplicate_deviation = abs(duplicate_fraction - validation_fraction)

        score = product_deviation + duplicate_deviation

        # Retain the split with the lowest score
        if best is None or score < best[0]:
            best = (score, validation_mask, fit_rows, validation_rows)

    # Check valid split
    assert best is not None, "No valid internal split"

    # Extract selected split
    _, validation_mask, fit_rows, validation_rows = best

    # No overlapping
    fit_model_ids = set(local_labels[~validation_mask])
    validation_model_ids = set(local_labels[validation_mask])
    assert not fit_model_ids & validation_model_ids

    return validation_mask, fit_rows, validation_rows
