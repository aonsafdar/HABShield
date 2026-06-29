import json
import numpy as np

def load_fold_normalization_stats(
    stats_path: str,
    fold_name: str,
    selected_modal: list,
    modal_list: list,
):
    """
    from modality_log_statistics.json get the mean/std of cv fold
    return two np.array, (K, ) following the sequence of selected_modal
    """
    with open(stats_path, "r") as f:
        all_stats = json.load(f)

    fold_stats = all_stats[fold_name]  # dict: modal_name -> stats

    means = []
    stds = []
    for idx in selected_modal:
        modal_name = modal_list[idx]
        s = fold_stats[modal_name]
        means.append(s["mean"])
        stds.append(s["std"])

    means = np.array(means, dtype=np.float32)
    stds = np.array(stds, dtype=np.float32)

    return means, stds
