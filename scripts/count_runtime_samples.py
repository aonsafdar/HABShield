#!/usr/bin/env python
"""Count actual runtime samples: CSV rows that have existing, valid .npy files."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from configs.habnet_config import create_habnet_config
from src.datasets.hab_dataset import HABDataset

def main():
    config = create_habnet_config()
    datacube_dir = config['paths']['datacube_dir']
    label_col = config['label']['label_col']
    splits_dir = config['paths']['splits_dir']

    print("datacube_dir:", datacube_dir)
    print()

    totals = []
    for fold in ['outer_fold_1', 'outer_fold_2', 'outer_fold_3']:
        print(f"=== {fold} ===")
        for split_name, csv_name, fold_model_suffix in [
            ('inner_fold_1 train', f'{fold}/inner_fold_1/train.csv', f'{fold}_inner_fold_1'),
            ('inner_fold_1 val', f'{fold}/inner_fold_1/val.csv', f'{fold}_inner_fold_1'),
            ('inner_fold_2 train', f'{fold}/inner_fold_2/train.csv', f'{fold}_inner_fold_2'),
            ('inner_fold_2 val', f'{fold}/inner_fold_2/val.csv', f'{fold}_inner_fold_2'),
            ('outer_train', f'{fold}/outer_train.csv', f'{fold}_outer_train'),
            ('test', f'{fold}/test.csv', f'{fold}_outer_train'),
        ]:
            path = f'{splits_dir}/{csv_name}'
            df = pd.read_csv(path)
            fold_model_name = f'HABNet_{fold_model_suffix}'
            ds = HABDataset(df, datacube_dir, label_col=label_col, fold_model_name=fold_model_name)
            in_csv = len(df)
            actual = len(ds)
            print(f"  {split_name:20s}: CSV={in_csv:5d}  ->  actual={actual:5d}  (dropped {in_csv - actual})")
        print()

        ot_df = pd.read_csv(f'{splits_dir}/{fold}/outer_train.csv')
        te_df = pd.read_csv(f'{splits_dir}/{fold}/test.csv')
        fm = f'HABNet_{fold}_outer_train'
        ot_ds = HABDataset(ot_df, datacube_dir, label_col=label_col, fold_model_name=fm)
        te_ds = HABDataset(te_df, datacube_dir, label_col=label_col, fold_model_name=fm)
        csv_tot = len(ot_df) + len(te_df)
        actual_tot = len(ot_ds) + len(te_ds)
        totals.append((fold, csv_tot, actual_tot))
        print(f"  {fold} total: {csv_tot} in CSV -> {actual_tot} actual")
        print()

    print("=== Summary ===")
    total_csv = sum(t[1] for t in totals)
    total_actual = sum(t[2] for t in totals)
    print(f"Total in splits (3 folds): {total_csv} rows in CSV")
    print(f"Total actual at runtime:   {total_actual} samples")
    print(f"Dropped overall:           {total_csv - total_actual} rows (missing/corrupt .npy)")

if __name__ == '__main__':
    main()
