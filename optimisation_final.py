from itertools import groupby
from pathlib import Path

import time
import json
import uuid

import numpy as np
import pandas as pd
import optuna
import xgboost

import msm_final
import xgboost_classifier_final as xgb
import clustering_final
import feature_cache_final
import cache_final


#=========================
# Exact epsilon optimisation
#=========================

def clustering_metrics(tp, num_predictions, num_duplicates):

    if num_predictions:
        precision = tp / num_predictions
    else:
        precision = 0.0
    if num_duplicates:
        recall = tp / num_duplicates
    else:
        recall = 0.0
        
    denominator = num_predictions + num_duplicates
    if denominator:
        f1 = 2 * tp / denominator
    else:
        f1 = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "F1": f1
    }


def effective_thresholds(history):

    running_threshold = 0.0

    for distance, i, j in history:
        running_threshold = max(running_threshold, float(distance))

        yield running_threshold, i, j


def exact_epsilon(history, num_products, truth):
    
    truth = {(min(i, j), max(i, j)) for i, j in truth if i != j}
    num_duplicates = len(truth)

    clusters = {i: {i} for i in range(num_products)}
    
    tp = 0
    num_predictions = 0

    best = None

    grouped_merges = groupby(effective_thresholds(history), key=lambda merge: merge[0])

    for epsilon, merges in grouped_merges:
        if epsilon > 1:
            break
        if best is None and epsilon > 0:
            best = {
                "epsilon": 0.0,
                **clustering_metrics(
                    tp,
                    num_predictions,
                    num_duplicates
                )
            }
        for _, i, j in merges:
            first_cluster = clusters[i]
            second_cluster = clusters[j]

            num_predictions += (len(first_cluster) * len(second_cluster))
            tp += sum((min(x, y), max(x, y)) in truth for x in first_cluster for y in second_cluster)

            first_cluster.update(second_cluster)
            del clusters[j]
            
        result = {
            "epsilon": float(epsilon),
            **clustering_metrics(
                tp,
                num_predictions,
                num_duplicates
            )
        }
        
        if best is None or result["F1"] > best["F1"]:
            best = result

    if best is None:
        best = {
            "epsilon": 0.0,
            **clustering_metrics(
                tp,
                num_predictions,
                num_duplicates
            )
        }

    return best


#=========================
# Internal validation
#=========================

def internal_split(dataset, labels, seed, validation_fraction=0.30):

    local_labels = np.asarray(labels)[dataset["indices"]]
    groups = np.unique(local_labels)

    rng = np.random.default_rng(seed)

    pairs = dataset["data"]["pairs"]

    y = xgb.labels_for(dataset).astype(bool)

    num_positive_pairs = y.sum()
    num_validation_groups = round(validation_fraction * len(groups))

    best = None

    for _ in range(300):

        val_groups = rng.permutation(groups)[:num_validation_groups]
        val = np.isin(local_labels, val_groups)

        pair_membership = val[pairs]

        fit_rows = ~pair_membership.any(axis=1)
        val_rows = pair_membership.all(axis=1)

        fit_positives = y[fit_rows].sum()
        val_positives = y[val_rows].sum()

        if min(fit_positives, val_positives) == 0:
            continue

        fit_negatives = fit_rows.sum() - fit_positives
        val_negatives = val_rows.sum() - val_positives

        if min(fit_negatives, val_negatives) == 0:
            continue

        product_error = abs(val.mean() - validation_fraction)
        positive_error = abs(val_positives / max(1, num_positive_pairs) - validation_fraction)

        score = product_error + positive_error

        if best is None or score < best[0]:
            best = (score, val, fit_rows, val_rows)

    if best is None:
        raise ValueError("No valid internal split")

    _, val, fit_rows, val_rows = best

    assert not (set(local_labels[val]) & set(local_labels[~val]))

    return val, fit_rows, val_rows


#=========================
# Default parameters
#=========================

msm_defaults = {
    "alpha": 0.5,
    "beta": 0.5,
    "gamma": 0.5,
    "mu": 0.5,
    "cosine_weight": 0.1,
    "model_word_weight": 0.4,
    "conflict_strength": 0.0
}

xgb_defaults = {
    "key_matching_threshold": 0.5,
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 2.0,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 2.0,
    "reg_alpha": 0.01
}


#=========================
# Parameter search spaces
#=========================

def suggest_msm(trial):

    params = {}

    for name in msm_defaults:
        params[name] = trial.suggest_float(name, 0.0, 1.0)

    return params


def suggest_xgb(trial):

    params = {
        "key_matching_threshold": trial.suggest_float("key_matching_threshold", 0.0, 1.0),
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 8, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 2.0, log=True)
    }

    return params


#=========================
# Early stopping
#=========================

def completed_trials(study):
    
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]

    return complete


def converged(study, settings, method):

    complete = completed_trials(study)

    if len(complete) < settings["min_trials"]:
        return False

    if method == "msm":
        best_position = max(range(len(complete)), key=lambda i: complete[i].value)
        trials_since_best = (len(complete) - 1 - best_position)

        return trials_since_best >= settings["patience"]

    trials_since_best = (complete[-1].number - study.best_trial.number)

    return trials_since_best >= settings["patience"]


#=========================
# Cache fingerprints
#=========================

def source_key():

    modules = (msm_final, xgb, clustering_final, feature_cache_final, cache_final)
    optimisation_source = Path(__file__).read_bytes()
    module_sources = [Path(module.__file__).read_bytes() for module in modules]

    return cache_final.fingerprint(
        optimisation_source,
        *module_sources,
        np.__version__,
        optuna.__version__,
        xgboost.__version__
    )


def dataset_key(dataset):

    base_fingerprint = str(dataset["data"]["fingerprint"])
    extra_fingerprint = str(dataset["extra"]["fingerprint"])
    indices = dataset["indices"]
    truth = tuple(sorted(dataset["truth"]))
    additional = dataset["additional"]

    return cache_final.fingerprint(
        base_fingerprint,
        extra_fingerprint,
        indices,
        truth,
        additional
    )


#=========================
# Study management
#=========================

def run_study(objective, method, bootstrap, key, warm_starts, settings, output):

    study_name = f"{method}_b{bootstrap}_{key}"
    storage = ("sqlite:///" + str((output / "studies.db").resolve()))

    sampler = optuna.samplers.TPESampler(seed=2026 + bootstrap, n_startup_trials=settings["startup_trials"])
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        sampler=sampler
    )

    if not study.trials:
        for params in warm_starts:
            study.enqueue_trial(params, skip_if_exists=True)

    def stop(study, trial):
        if converged(study, settings, method):
            study.stop()

    before = len(completed_trials(study))
    remaining_trials = settings["max_trials"] - before
    if remaining_trials > 0:
        if not converged(study, settings, method):
            study.optimize(objective, n_trials=remaining_trials, callbacks=[stop], n_jobs=1)

    after = len(completed_trials(study))
    new_trials = after - before

    return study, new_trials


#=========================
# MSM optimisation
#=========================

def optimise_msm(dataset, bootstrap, r, warm, settings, output, key):

    starts = [msm_defaults.copy()]

    if warm is not None and warm not in starts:
        starts.append(warm)

    def objective(trial):
        
        params = suggest_msm(trial)
        history = msm_final.history(dataset, r, params)

        result = exact_epsilon(history, len(dataset["indices"]), dataset["truth"])
        trial.set_user_attr("epsilon", result["epsilon"])

        return result["F1"]
        
    study_key = cache_final.fingerprint(key, dataset["rows"][r], starts)

    study, new_trials = run_study(objective, "msm", bootstrap, study_key, starts, settings, output)

    params = study.best_params
    history = msm_final.history(dataset, r, params)
    result = exact_epsilon(history, len(dataset["indices"]), dataset["truth"])

    return {
        "params": params,
        "epsilon": result["epsilon"],
        "trials": len(completed_trials(study)),
        "new_trials": new_trials,
        "study_name": study.study_name,
        "training_f1": result["F1"]
    }


#=========================
# XGBoost optimisation
#=========================

def optimise_xgb(dataset, bootstrap, r, internal, y, warm, memo, settings, output, key):

    val, fit_mask, val_mask = internal
    ids = dataset["rows"][r]
    fit_ids = ids[fit_mask[ids]]
    val_ids = ids[val_mask[ids]]
    pool_r = r

    minimum = settings["min_class_count"]

    # Fallback option (training)
    if not xgb.sufficient(y, fit_ids, minimum):

        pool_r = None

        for k in sorted(dataset["rows"], reverse=True):
            if k >= r:
                continue
            alternative_ids = dataset["rows"][k]
            alternative_fit_ids = alternative_ids[fit_mask[alternative_ids]]

            if xgb.sufficient(y, alternative_fit_ids, minimum):
                pool_r = k
                break

        if pool_r is None:
            raise ValueError(
                f"No adequate training pool "
                f"for bootstrap {bootstrap}, r={r}"
            )

    pool_ids = dataset["rows"][pool_r]
    fit_pool = pool_ids[fit_mask[pool_ids]]

    # Actual duplicates (internal)
    fit_truth = {pair for pair in dataset["truth"] if not val[pair[0]] and not val[pair[1]]}
    val_truth = {pair for pair in dataset["truth"] if val[pair[0]] and val[pair[1]]}

    # Identical configurations, use cache
    memo_key = cache_final.fingerprint(key, y, val, ids, pool_ids)

    if memo_key in memo:
        result = {
            **memo[memo_key],
            "pool_r": pool_r,
            "reused": True,
            "new_trials": 0
        }

        return result

    # Parameter evaluation
    prediction_ids = np.union1d(fit_ids, val_ids)

    def evaluate_params(params):

        model = xgb.fit_classifier(dataset, fit_pool, params, 2026 + bootstrap, settings["threads"])

        probabilities = xgb.probabilities_for(model, dataset, prediction_ids, params)

        fit_history = xgb.history(dataset, r, probabilities, fit_mask)
        fit_result = exact_epsilon(fit_history, len(val), fit_truth)

        epsilon = fit_result["epsilon"]

        val_history = xgb.history(dataset, r, probabilities, val_mask)
        val_result = evaluate_history(val_history, len(val), epsilon, val_truth)

        score = val_result["F1"]

        return epsilon, score

    # Fallback checks
    insufficient_validation = (not len(val_ids) or not y[val_ids].any() or not len(fit_ids))

    if insufficient_validation:
        params = warm or xgb_defaults.copy()
        _, score = evaluate_params(params)

        result = {
            "params": params,
            "validation_f1": score,
            "trials": 0,
            "new_trials": 0,
            "status": "insufficient_validation",
            "study_name": ""
        }

    # TPE optimisation
    else:
        def objective(trial):

            params = suggest_xgb(trial)
            epsilon, score = evaluate_params(params)
            trial.set_user_attr("epsilon", epsilon)

            return score

        starts = []

        if warm is not None:
            starts.append(warm)

        study_key = cache_final.fingerprint(memo_key, starts)
        study, new_trials = run_study(objective, "xgb", bootstrap, study_key, starts, settings, output)
        result = {
            "params": study.best_params,
            "validation_f1": study.best_value,
            "trials": len(completed_trials(study)),
            "new_trials": new_trials,
            "status": "optimised",
            "study_name": study.study_name
        }

    result.update({"pool_r": pool_r, "reused": False})
    memo[memo_key] = result

    return result


#=========================
# Fixed parameter 
# evaluation
#=========================

def evaluate_history(history, num_products, epsilon, truth):

    clusters = clustering_final.clusters_from_history(history, num_products, epsilon)
    predicted = clustering_final.clusters_to_pairs(clusters)

    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    metrics = clustering_metrics(tp, len(predicted), len(truth))

    return {
        **metrics,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }


def evaluate_split(dataset, r, history, epsilon):

    raw = set(dataset["candidates"][r])
    truth = dataset["truth"]
    n = len(dataset["indices"])
    eligible = {tuple(pair) for pair in dataset["data"]["pairs"][dataset["rows"][r]]}

    num_candidates = len(raw)
    num_eligible = len(eligible)
    num_duplicates = len(truth)
    num_detected_duplicates = len(raw & truth)
    num_filtered_duplicates = len(eligible & truth)
    num_possible_pairs = n * (n - 1) / 2
    foc = num_candidates / max(1, num_possible_pairs)
    pc = num_detected_duplicates / max(1, num_duplicates)
    pq = num_detected_duplicates / max(1, num_candidates)
    f1_star = 2 * pc * pq / max(pc + pq, 1e-15)
    pc_filtered = num_filtered_duplicates / max(1, num_duplicates)

    result = evaluate_history(history, n, epsilon, truth)

    assert result["recall"] <= pc_filtered + 1e-10

    return {
        "FoC": foc,
        "PC": pc,
        "PQ": pq,
        "F1_star": f1_star,
        "PC_filtered": pc_filtered,
        "candidate_pairs": num_candidates,
        "eligible_pairs": num_eligible,
        "true_candidate_pairs": num_detected_duplicates,
        "true_duplicate_pairs": num_duplicates,
        **result
    }


#=========================
# Bootstrap execution
#=========================

def run_bootstrap(method, bootstrap, train, test, labels, settings, output):

    # Initialise bootstrap
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    assert not np.intersect1d(train["indices"], test["indices"]).size
    assert set(train["rows"]) == set(test["rows"])

    train_labels = np.asarray(labels)[train["indices"]].tolist()
    
    key = cache_final.fingerprint(source_key(), dataset_key(train), settings, bootstrap, method, train_labels)

    configs = {}
    warm = None
    memo = {}

    # Set order
    if method == "msm":
        order = sorted(train["rows"], reverse=True)
    elif method == "xgb":
        order = sorted(train["rows"], key=lambda r: abs(np.log(r / 5)))
        internal = internal_split(train, labels, 2026 + bootstrap, settings["validation_fraction"])
        y = xgb.labels_for(train)
    else:
        raise ValueError(method)

    # Optimise
    for r in order:
        start = time.perf_counter()
        if method == "msm":
            config = optimise_msm(
                train,
                bootstrap,
                r,
                warm,
                settings,
                output,
                key
            )
            warm = config["params"]
        else:
            config = optimise_xgb(
                train,
                bootstrap,
                r,
                internal,
                y,
                warm,
                memo,
                settings,
                output,
                key
            )
            if config["status"] == "optimised":
                warm = config["params"]

        config["optimisation_seconds"] = (time.perf_counter() - start)
        configs[r] = config

        print(
            f"{method}: "
            f"b={bootstrap}, "
            f"r={r}, "
            f"trials={config['trials']}, "
            f"{config['optimisation_seconds']:.1f}s"
        )

    if method == "msm":
        selected_r = max(configs, key=lambda r: (configs[r]["training_f1"], -len(train["candidates"][r])))
    else:
        valid = [r for r in configs if configs[r]["status"] == "optimised"]
        selected_r = max(valid, key=lambda r: ( configs[r]["validation_f1"], -len(train["candidates"][r])))

    # Model evaluation
    records = []
    importance = []

    for r, config in sorted(configs.items()):
        params = config["params"]

        # MSM
        if method == "msm":
            epsilon = config["epsilon"]
            train_history = msm_final.history(train, r, params)
            test_history = msm_final.history(test, r, params)

        # XGBoost
        else:
            pool_r = config["pool_r"]
            pool_ids = train["rows"][pool_r]
            model = xgb.fit_classifier(train, pool_ids, params, 2026 + bootstrap, settings["threads"])

            train_probabilities = xgb.probabilities_for(model, train, train["rows"][r], params)
            train_history = xgb.history(train, r, train_probabilities)
            train_result = exact_epsilon(train_history, len(train["indices"]), train["truth"])

            epsilon = train_result["epsilon"]

            test_probabilities = xgb.probabilities_for(model, test, test["rows"][r], params)
            test_history = xgb.history(test, r, test_probabilities)

            # Save output
            model_dir = output / "models"
            model_dir.mkdir(exist_ok=True)
            model_path = (model_dir / f"b{bootstrap}_r{r}.json")
            model.save_model(str(model_path))

            for i, value in enumerate(model.feature_importances_):
                importance.append({
                    "bootstrap": bootstrap,
                    "r": r,
                    "feature_index": i,
                    "importance": float(value)
                })

        # Evaluate train and test sets

        evaluation_splits = [
            ("train", train, train_history),
            ("test", test, test_history)
        ]

        for split, dataset, history in evaluation_splits:
            metadata = {
                k: v
                for k, v in config.items()
                if k not in (
                    "params",
                    "epsilon",
                    "training_f1"
                )
            }

            if split == "test":
                metadata.update({
                    "new_trials": 0,
                    "optimisation_seconds": 0.0
                })

            metrics = evaluate_split(dataset, r, history, epsilon)

            # Store the complete evaluation result
            record = {
                "bootstrap": bootstrap,
                "split": split,
                "variant": "wmwdd_" + method,
                "r": r,
                "selected": r == selected_r,
                "epsilon": epsilon,
                "decimals": dataset["decimals"],
                "parameters": json.dumps(params),
                **params,
                **metadata,
                **metrics
            }

            records.append(record)

    # Save output
    if importance:
        importance_path = (output / f"bootstrap_{bootstrap}_importance.csv")
        importance_table = pd.DataFrame(importance)
        importance_table.to_csv(importance_path, index=False)

    return pd.DataFrame(records)


#=========================
# Experiment execution
#=========================

def run_experiment(method, feature_datasets, labels, settings, output, use_cache=True):

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    if not use_cache:
        experiment_id = uuid.uuid4().hex
        output = output / ("fresh_" + experiment_id)
        output.mkdir()

    frames = []

    bootstraps = sorted({bootstrap for bootstrap, _ in feature_datasets})

    # Execute all bootstraps
    for bootstrap in bootstraps:
        train = feature_datasets[bootstrap, "train"]
        test = feature_datasets[bootstrap, "test"]
        train_labels = np.asarray(labels)[train["indices"]].tolist()

        configuration_records = []

        for r in sorted(train["rows"]):
            configuration_records.append((
                r,
                train["rows"][r].tolist(),
                test["rows"][r].tolist(),
                sorted(train["candidates"][r]),
                sorted(test["candidates"][r])
            ))

        key = cache_final.fingerprint(
            source_key(),
            dataset_key(train),
            dataset_key(test),
            settings,
            method,
            bootstrap,
            train_labels,
            tuple(configuration_records)
        )

        path = (output / f"bootstrap_{bootstrap}_{key}_results.csv")

        # Load existing bootstrap
        if use_cache and path.exists():
            frame = pd.read_csv(path, float_precision="round_trip")

        # New bootstrap
        else:
            frame = run_bootstrap(
                method,
                bootstrap,
                train,
                test,
                labels,
                settings,
                output
            )

            temporary = path.with_suffix(".tmp")
            frame.to_csv(temporary, index=False)
            temporary.replace(path)

        frames.append(frame)

    # Combine and save results
    results = pd.concat(frames, ignore_index=True)
    results.to_csv(output / "final_results.csv", index=False)

    selected_results = results.loc[(results["split"] == "test") & results["selected"]]
    selected_results.to_csv(output / "selected_test_results.csv", index=False)

    return results