import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix

#=========================
# Training vocabulary
#=========================

def fit_vocabulary(train_words):

    frequencies = Counter()
    for words in train_words:
        frequencies.update(words)

    vocabulary = sorted(frequencies)
    index = {word: i for i, word in enumerate(vocabulary)}
    document_frequency = np.array([frequencies[word] for word in vocabulary], dtype=np.float64)

    return {
        "vocabulary": vocabulary,
        "index": index,
        "document_frequency": document_frequency,
        "n_train": len(train_words)
    }


#=========================
# Sparse binary 
# representation
#=========================

def transform_words(product_words, fitted):

    rows = []
    columns = []
    index = fitted["index"]

    for product_index, words in enumerate(product_words):
        for word in words:
            if word in index:
                rows.append(index[word])
                columns.append(product_index)

    values = np.ones(len(rows), dtype=np.float64)
    shape = (len(fitted["vocabulary"]), len(product_words))

    return csr_matrix((values, (rows, columns)), shape=shape)
