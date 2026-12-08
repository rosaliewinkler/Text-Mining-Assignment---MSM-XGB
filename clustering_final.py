import numpy as np
import heapq
from itertools import combinations

#=========================
# Adapted
# single-linkage clustering
#=========================

def adapted_single_linkage_sparse(num_products, finite_edges):

    active = set(range(num_products))
    distances = {i: {} for i in range(num_products)}
    heap = []

    #=========================
    # Initialise finite edges
    #=========================

    for distance, i, j in finite_edges:

        if i == j:
            continue
        if not np.isfinite(distance):
            continue

        i, j = min(i, j), max(i, j)
        distances[i][j] = distance
        distances[j][i] = distance

        heap.append((distance, i, j))

    heapq.heapify(heap)
    merge_history = []

    #=========================
    # Merge clusters
    #=========================

    while heap:
        min_distance, i, j = heapq.heappop(heap)

        if i not in active or j not in active:
            continue
        if min_distance != distances[i].get(j, np.inf):
            continue

        merge_history.append((min_distance, i, j))

        neighbours_i = distances[i]
        neighbours_j = distances[j]

        common_neighbours = (neighbours_i.keys() & neighbours_j.keys())
    
        new_distances = {k: min(neighbours_i[k], neighbours_j[k]) for k in common_neighbours
                         if k != i and k != j}

        affected_neighbours = (neighbours_i.keys() | neighbours_j.keys())

        for k in affected_neighbours:
            if k == i or k == j:
                continue

            distances[k].pop(i, None)
            distances[k].pop(j, None)

        active.remove(j)
        del distances[j]

        distances[i] = {}

        for k, distance in new_distances.items():
            distances[i][k] = distance
            distances[k][i] = distance

            heapq.heappush(heap, (distance, min(i, k), max(i, k)))

    return merge_history


def adapted_single_linkage_history(distance_matrix):

    num_products = distance_matrix.shape[0]
    rows, columns = np.triu_indices(num_products, k=1)
    values = distance_matrix[rows, columns]
    valid = np.isfinite(values)
    finite_edges = zip(values[valid], rows[valid], columns[valid])

    return adapted_single_linkage_sparse(num_products, finite_edges)


#=========================
# Reconstruct clusters
# for epsilon
#=========================

def clusters_from_history(merge_history, num_products, epsilon):

    clusters = {i: {i} for i in range(num_products)}

    for distance, i, j in merge_history:
        if distance > epsilon:
            break
        if i not in clusters or j not in clusters:
            continue
        clusters[i].update(clusters[j])
        del clusters[j]

    return list(clusters.values())


#=========================
# Convert clusters
# to duplicate pairs
#=========================

def clusters_to_pairs(clusters):

    predicted_pairs = set()

    for cluster in clusters:
        if len(cluster) > 1:
            predicted_pairs.update(combinations(sorted(cluster), 2))

    return predicted_pairs


#=========================
# Pairwise distance input
#=========================

def history_from_distances(num_products, pairs, values):

    if len(pairs) != len(values):
        raise ValueError('Pair and distance counts must agree')

    finite_edges = ((float(distance), int(i), int(j)) for distance, (i, j) in zip(values, pairs))

    return adapted_single_linkage_sparse(num_products, finite_edges)
