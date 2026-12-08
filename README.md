# Weighted Model Word Duplicate Detection (WMWDD)

This repository provides an overview of the file structure, the data that needs to be downloaded, the folder structure, the required Python packages, and a recommended workflow for reproducing the WMWDD model.

The goal of this research is to identify as many duplicate pairs as possible, based on products from four different webshops, in the most efficient and accurate manner. Taking MSMP+ as a starting point, this study investigates the extent to which duplicate detection quality can be improved through enhanced product representations and matching techniques, while keeping the number of required product comparisons to a minimum.

## Methodology
The methodology can be broadly divided into three parts:

1. Product representation
   - Extensive data cleaning/preprocessing of the available dataset
   - Performing numerical normalisations and converting units of measurement to a standard quantity
   - Improving and expanding the extraction of model words
   - Creating weighted product representations
2. Candidate selection
   - Weighted MinHash
   - Locality-Sensitive Hashing (LSH)
3. Matching and duplicate detection
   - For matching, either an extended Multi-component Similarity Method (WMWDD-MSM)
     is used, or XGBoost (WMWDD-XGB) is selected
   - Adapted single-linkage clustering

Although a distinction can be made between two different extensions within the matching procedure, it is important to note that the product representation, candidate selection, and clustering are the same for both methods.

## Repository Structure
| File | Description |
|---|---|
| `main.ipynb` | Central notebook in which the entire experimental procedure can be carried out step by step |
| `preprocessing_final.py` | Data cleaning and preprocessing of the raw data |
| `numeric_normalisation_final.py` | Performing numerical normalization and unit conversion |
| `model_words_final.py` | Extracting model words from product titles (and product specifications) |
| `binary_vectors_final.py` | Constructing the binary matrix based on the extracted model words |
| `weighting_final.py` | Determining the weights of the model words |
| `minhash_final.py` | Implementation of (Weighted) MinHash |
| `lsh_final.py` | Locality-Sensitive Hashing |
| `similarity_final.py` | Calculating similarity measures |
| `msm_final.py` | Matching procedure based on MSM |
| `pairwise_features_final.py` | Extracting features between product pairs |
| `xgboost_classifier_final.py` | Matching procedure using XGBoost |
| `clustering_final.py` | Adapted single-linkage clustering |
| `bootstrapping_final.py` | Constructing and generating bootstraps |
| `optimisation_final.py` | Hyperparameter optimisation |
| `cache_final.py` | Managing cache files|
| `feature_cache_final.py` | Managing cache files that relate specifically to the XGBoost matching procedure |
| `tv_brands_final.py` | Information about well-known television brands |
| `evaluation_final.py` | Evaluation of the experimental results |
| `plotting_final.py` | Visualisation of the experimental results |
| `tables_final.py` | Generating tables that correspond to the experimental results |
| `requirements.txt` | The required Python packages and installations |
| `results/` | Folder in which all results, tables, and figures are stored |
| `.gitignore`  | Excluding external data files and generated cache documents|

## Installation

The entire study was conducted in JupyterLab using Python 3.12.16.
All required Python packages and their corresponding versions are included in `requirements.txt`.

Once the entire repository has been downloaded, all required packages can be installed via:
```bash
pip install -r requirements.txt
```

## Data Availability

### Product Dataset
During this research, the following television dataset is used: `TVs-all-merged.json`.
To reproduce the results, it is necessary to download the dataset. However, the dataset is not made publicly available in this repository. Researchers interested in reproducing this study will need to contact the owner of the dataset (dr. F. Frasincar).
Once the dataset has been downloaded, a subfolder named `data` must be created in the main directory, the dataset can be stored here: `data/TVs-all-merged.json`.

### Literature Reference Data
To make it possible to compare the results of this study with existing literature, it is important that the results from Hartveld et al. (2018) are digitised and stored in the subfolder `data`: `data/bron7_digitized_results.csv`.
The available code also yields results even if the findings from the literature are not digitised. In that case, the comparison with MSMP+ is omitted, and only the results from the study itself are displayed.

## Reproducing the Study
The experimental results can be reproduced by following the steps below:
1. Download the repository.
2. Install the required Python packages.
3. Download the original television dataset and place it in the `data/` subfolder.
4. Open `main.ipynb`.
5. Restart the kernel and execute all cells in sequence, from top to bottom.

## Experimental Evaluation
The developed method is evaluated using five bootstraps. For each bootstrap, the product representations and optimal hyperparameters are re-optimised based on the training set. These results are then applied to the test set, after which the performance can be evaluated.

Candidate selection is evaluated based on three metrics: Pair Completeness (PC), Pair Quality (PQ), and their harmonic mean (F1^*).
The final detection quality is assessed using the precision, recall, and F1-score after clustering.
Furthermore, all metrics are plotted against the Fraction of Comparisons (FoC).

## Computational Efficiency
To limit the computation time of the overall methodology, stored intermediate results are used wherever possible (via caching). This avoids the need to perform the same calculations multiple times, thereby enhancing the efficiency of the methodology. Intermediate results that are cached include, among others, MinHash signatures, candidate pairs selected by LSH, and pairwise calculations of similarity measures.

The generated cache files are excluded from this repository. However, the creation of all necessary subdirectories and cache files is incorporated into the provided code. As a result, intermediate results are automatically saved the first time the methodology is executed.

## Results
Finally, all results, tables, and plots are saved in the subfolder `results/`.

## References
Hartveld, A., van Keulen, M., Mathol, D., van Noort, T.,
Plaatsman, T., Frasincar, F., & Schouten, K.: An LSH-based model-words-driven product duplicate detection method. In *International Conference on Advanced Information Systems Engineering (CAiSE 2018).* pp. 409-423. Springer (2018).  