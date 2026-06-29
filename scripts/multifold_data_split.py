import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, TimeSeriesSplit


def create_default_config():
    return {
        'paths': {
            'splits_dir': '/home/user/HABShield/data/splits',
            'proc_gt': '/home/user/HABShield/data/datacubes_bands_day10_2016_2024/hab_sample_with_datacube.csv'
        },
        'split': {
            # 'test_size': 0.2,
            # 'val_size': 0.4, # default in sklearn.model_selection.train_test_split()
            'random_state': 42,
            # multifold setup
            # 'n_folds': 5,
            # 'fold_strategy': 'temporal',  # 'stratified', 'temporal', 'random'
            'time_col': 'date',
            'use_multi_fold': True,
            # nested cross-validation setup
            'use_nested_cv': True,
            'use_custom_nested_cv': True,
            'outer_folds': 5,
            'inner_folds': 2
        }
    }


class MultiFoldDataSplitter:

    def __init__(self, config: Dict):
        self.config = config
        self.splits_dir = Path(config['paths']['splits_dir'])
        self.splits_dir.mkdir(parents=True, exist_ok=True)

    def create_multi_fold_splits(
            self,
            records: pd.DataFrame,
            time_col: str = 'SAMPLE_DATE',
            target_col: str = 'LABEL',
            n_folds: int = None,
            fold_strategy: str = None, # 'stratified', 'temporal', 'random'
            save_splits: bool = True,
            min_class_samples: int = 5
    ) -> Dict[str, Dict[str, pd.DataFrame]]:

        n_folds = n_folds or self.config['split']['n_folds']
        fold_strategy = fold_strategy or self.config['split']['fold_strategy']

        print(f"=== Create #{n_folds} folds Dataset Split (Strategy: {fold_strategy}) ===")

        records_work = records.copy() # make a copy to avoid modifying the original data

        if time_col in records_work.columns and fold_strategy == 'temporal':
            if time_col == 'Year' and records_work[time_col].dtype in ['int64', 'int32']:
                temp_datetime = pd.to_datetime(records_work[time_col].astype(str) + '-01-01')
            else:
                temp_datetime = pd.to_datetime(records_work[time_col])
            records_sorted = records_work.iloc[temp_datetime.sort_values().index].reset_index(drop=True)
        else:
            records_sorted = records_work.reset_index(drop=True)

        # Check the number of positive samples
        positive_samples = records_sorted[target_col].sum()
        total_samples = len(records_sorted)

        print(f"# total_samples: {total_samples}")
        print(f"# positive_samples: {positive_samples} ({positive_samples / total_samples:.3f})")

        if fold_strategy == 'temporal':
            fold_splits = self._create_temporal_folds(
                records_sorted, target_col, n_folds, min_class_samples
            )
        elif fold_strategy == 'stratified':
            fold_splits = self._create_stratified_folds(
                records_sorted, target_col, n_folds, min_class_samples
            )
        else:  # random
            fold_splits = self._create_random_folds(
                records_sorted, target_col, n_folds, min_class_samples
            )

        self._validate_all_folds(fold_splits, target_col, min_class_samples)

        if save_splits:
            self._save_multi_fold_splits(fold_splits, fold_strategy)

        return fold_splits

    def _create_stratified_folds(
            self,
            records: pd.DataFrame,
            target_col: str,
            n_folds: int,
            min_class_samples: int
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Keep the consistent ratio of P/N samples in each fold.
        """

        # split train&val and test, and the test set is fixed
        test_size = self.config['split']['test_size']
        train_val, test = train_test_split(
            records,
            test_size=test_size,
            stratify=records[target_col],
            random_state=self.config['split']['random_state']
        )

        # for train&val k-fold
        skf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=self.config['split']['random_state']
        )

        fold_splits = {}
        # for each fold, combine different folds of train&val and test
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_val, train_val[target_col])):
            fold_name = f"fold_{fold_idx + 1}"

            train_fold = train_val.iloc[train_idx].reset_index(drop=True)
            val_fold = train_val.iloc[val_idx].reset_index(drop=True)

            fold_splits[fold_name] = {
                'train': train_fold,
                'val': val_fold,
                'test': test.copy().reset_index(drop=True)
            }

        return fold_splits

    def _create_temporal_folds(
            self,
            records: pd.DataFrame,
            target_col: str,
            n_folds: int,
            min_class_samples: int
    ) -> Dict[str, Dict[str, pd.DataFrame]]:

        # records have been sorted by time_col at create_multi_fold_splits() using this strategy
        total_size = len(records)
        test_size = int(total_size * self.config['split']['test_size'])

        # test set assigned to the last part of records (most recent data)
        test = records.iloc[-test_size:].reset_index(drop=True)
        train_val = records.iloc[:-test_size].reset_index(drop=True)

        # Use TimeSeriesSplit for proper temporal folding
        tscv = TimeSeriesSplit(n_splits=n_folds)

        fold_splits = {}

        for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(train_val)):
            fold_name = f"fold_{fold_idx + 1}"

            train_fold = train_val.iloc[train_idx].reset_index(drop=True)
            val_fold = train_val.iloc[val_idx].reset_index(drop=True)

            fold_splits[fold_name] = {
                'train': train_fold,
                'val': val_fold,
                'test': test.copy()
            }

        return fold_splits

    def _create_random_folds(
            self,
            records: pd.DataFrame,
            target_col: str,
            n_folds: int,
            min_class_samples: int
    ) -> Dict[str, Dict[str, pd.DataFrame]]:

        # split train&val and test, and the test set is fixed
        test_size = self.config['split']['test_size']
        train_val, test = train_test_split(
            records,
            test_size=test_size,
            random_state=self.config['split']['random_state']
        )

        # k-fold split for train&val set
        kf = KFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=self.config['split']['random_state']
        )

        fold_splits = {}

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_val)):
            fold_name = f"fold_{fold_idx + 1}"

            train_fold = train_val.iloc[train_idx].reset_index(drop=True)
            val_fold = train_val.iloc[val_idx].reset_index(drop=True)

            fold_splits[fold_name] = {
                'train': train_fold,
                'val': val_fold,
                'test': test.copy().reset_index(drop=True)
            }

        return fold_splits

    def _validate_all_folds(self, fold_splits: Dict, target_col: str, min_class_samples: int):
        print("\n=== multifold split validation ===")

        for fold_name, splits in fold_splits.items():
            print(f"\n--- {fold_name} ---")

            self._validate_single_split(splits, target_col, min_class_samples)

    def _save_multi_fold_splits(self, fold_splits: Dict, fold_strategy: str):
        """保存多fold划分结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 创建fold专用目录
        fold_dir = self.splits_dir / f"multi_fold_{timestamp}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        split_info = {
            'timestamp': timestamp,
            'dataset': str(self.config['paths']['proc_gt']),
            'n_folds': len(fold_splits),
            'fold_strategy': fold_strategy,
            'folds': {}
        }

        # 保存每个fold的数据
        for fold_name, splits in fold_splits.items():
            fold_info = {'splits': {}}

            for split_name, split_data in splits.items():
                split_path = fold_dir / f"{fold_name}_{split_name}.csv"
                split_data.to_csv(split_path, index=False)

                fold_info['splits'][split_name] = {
                    'file': str(split_path),
                    'size': len(split_data),
                    'positive_ratio': split_data['label'].mean()
                }

            split_info['folds'][fold_name] = fold_info

        # 保存fold信息
        info_path = fold_dir / "multi_fold_info.json"
        with open(info_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        # 更新最新fold信息
        latest_path = self.splits_dir / f"latest_multi_fold.json"
        with open(latest_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        print(f"\n多Fold数据划分保存至: {fold_dir}")
        return info_path

    def load_multi_fold_splits(self, fold_info_path: Optional[str] = None) -> Dict[str, Dict[str, pd.DataFrame]]:
        if fold_info_path is None:
            fold_info_path = self.splits_dir / "latest_multi_fold.json"

        with open(fold_info_path, 'r') as f:
            split_info = json.load(f)

        fold_splits = {}

        for fold_name, fold_info in split_info['folds'].items():
            splits = {}
            for split_name, info in fold_info['splits'].items():
                splits[split_name] = pd.read_csv(info['file'])
            fold_splits[fold_name] = splits

        print(f"Load multifold dataset splits: {split_info['timestamp']} "
              f"({split_info['n_folds']} folds, {split_info['fold_strategy']} strategy)")
        return fold_splits

#### ====== single split ======
    def create_single_split(
            self,
            records: pd.DataFrame,
            time_col: str = 'SAMPLE_DATE',
            target_col: str = 'LABEL',
            save_splits: bool = True,
            min_class_samples: int = 5
    ) -> Dict[str, pd.DataFrame]:

        test_size = self.config['split']['test_size']
        val_size = self.config['split']['val_size']

        print("=== Create one fold split ===")

        # Convert into datetime
        if time_col in records.columns:
            print(f"Using {time_col} ")
            records[time_col] = pd.to_datetime(records[time_col])
            records_sorted = records.sort_values(time_col).reset_index(drop=True)
        else:
            print(f"Warning: {time_col} not found, using sequential split")
            records_sorted = records.reset_index(drop=True)

        # Check the number of positive samples
        positive_samples = records_sorted[target_col].sum()
        total_samples = len(records_sorted)

        print(f"# total_samples: {total_samples}")
        print(f"# positive_samples: {positive_samples} ({positive_samples/total_samples:.3f})")

        # If too few positive samples, adjust the segmentation
        if positive_samples < min_class_samples * 3:  # Each partition must have at least min_class_samples positive samples
            print(f"Warning: Too few positive samples({positive_samples})，Change to <stratified random split>")
            splits = self._fallback_stratified_split(records_sorted, target_col, test_size, val_size)
        else:
            splits = self._temporal_stratified_split_with_balance(
                records_sorted, target_col, test_size, val_size, min_class_samples
            )

        self._validate_single_split(splits, target_col, min_class_samples)

        if save_splits:
            self._save_single_splits(splits)

        return splits

    def _fallback_stratified_split(
            self,
            records: pd.DataFrame,
            target_col: str,
            test_size: float,
            val_size: float
    ) -> Dict[str, pd.DataFrame]:

        print("=== Create random data segmentation ===")

        train_val, test = train_test_split(
            records,
            test_size=test_size,
            stratify=records[target_col],
            random_state=self.config['split']['random_state']
        )

        val_size_adjusted = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            stratify=train_val[target_col],
            random_state=self.config['split']['random_state']
        )

        return {
            'train': train,
            'val': val,
            'test': test
        }

    def _temporal_stratified_split_with_balance(
            self,
            records: pd.DataFrame,
            target_col: str,
            test_size: float,
            val_size: float,
            min_class_samples: int
    ) -> Dict[str, pd.DataFrame]:

        positive_records = records[records[target_col] == 1].copy()
        negative_records = records[records[target_col] == 0].copy()

        n_pos = len(positive_records)
        n_neg = len(negative_records)

        # Get # positive_records for each split
        test_pos = max(min_class_samples, int(n_pos * test_size))
        val_pos = max(min_class_samples, int(n_pos * val_size))
        train_pos = n_pos - test_pos - val_pos

        # test dataset with similar proportion of positive and negative samples
        if train_pos < min_class_samples: # reduce train/val proportionally
            available = n_pos - min_class_samples
            test_pos = max(1, int(available * test_size / (test_size + val_size)))
            val_pos = max(1, available - test_pos)
            train_pos = n_pos - test_pos - val_pos

        print(f"Positive sample allocation: train={train_pos}, val={val_pos}, test={test_pos}")

        pos_splits = {
            'train': positive_records.iloc[:train_pos],
            'val': positive_records.iloc[train_pos:train_pos+val_pos],
            'test': positive_records.iloc[train_pos+val_pos:train_pos+val_pos+test_pos]
        }

        # Negative samples follows the same allocation
        neg_train_size = int(n_neg * (1 - test_size - val_size))
        neg_val_size = int(n_neg * val_size)
        neg_test_size = n_neg - neg_train_size - neg_val_size

        neg_splits = {
            'train': negative_records.iloc[:neg_train_size],
            'val': negative_records.iloc[neg_train_size:neg_train_size + neg_val_size],
            'test': negative_records.iloc[neg_train_size + neg_val_size:]
        }

        # Merge
        splits = {}
        for split_name in ['train', 'val', 'test']:
            splits[split_name] = pd.concat([
                pos_splits[split_name],
                neg_splits[split_name]
            ]).sort_index()

        return splits


#### ====== after creation ======

    def _validate_single_split(self, splits: Dict[str, pd.DataFrame], target_col: str, min_class_samples: int):
        print("\n=== single split validation ===")

        for split_name, split_data in splits.items():
            pos_count = split_data[target_col].sum()
            neg_count = len(split_data) - pos_count
            pos_ratio = pos_count / len(split_data) if len(split_data) > 0 else 0

            status = "✓"
            if pos_count < 1 or neg_count < 1:
                status = "⚠️ single label"
            elif pos_count < min_class_samples and split_name != 'train':
                status = f"⚠️ positive label less than {min_class_samples}"

            print(f"{split_name:>5}: {len(split_data):>4} samples | positives: {pos_count:>3} ({pos_ratio:.3f}) | negatives: {neg_count:>4} | {status}")

            if split_name in ['val', 'test'] and (pos_count == 0 or neg_count == 0):
                print(f"⚠️  Warning: {split_name} set contains only one category, so certain metrics cannot be calculated.")

    def _save_single_splits(self, splits: Dict[str, pd.DataFrame]):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        split_info = {
            'timestamp': timestamp,
            'dataset': str(self.config['paths']['proc_gt']),
            'splits': {}
        }

        for split_name, split_data in splits.items():
            split_path = self.splits_dir / f"{split_name}_{timestamp}.csv"
            split_data.to_csv(split_path, index=False)

            split_info['splits'][split_name] = {
                'file': str(split_path),
                'size': len(split_data),
                'positive_ratio': split_data['LABEL'].mean()
            }

        info_path = self.splits_dir / f"split_info_{timestamp}.json"
        with open(info_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        latest_path = self.splits_dir / "latest_split.json"
        with open(latest_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        print(f"Data splits saved to: {self.splits_dir}")
        return info_path

    def load_splits(self, split_info_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        if split_info_path is None:
            split_info_path = self.splits_dir / "latest_split.json"

        with open(split_info_path, 'r') as f:
            split_info = json.load(f)

        splits = {}
        for split_name, info in split_info['splits'].items():
            splits[split_name] = pd.read_csv(info['file'])

        print(f"Load data splits from: {split_info['timestamp']}")
        return splits


#### ====== Nested CV split ======
    def create_nested_cross_validation(
        self,
        records: pd.DataFrame,
        target_col: str = 'LABEL',
        outer_folds: int = 5,
        inner_folds: int = 3,
        save_splits: bool = True
    ) -> Dict[str, Dict]:
        """
        Create nested cross-validation splits with outer and inner loops.

        Args:
            records: Input DataFrame
            target_col: Target column name
            outer_folds: Number of outer folds for performance evaluation
            inner_folds: Number of inner folds for hyperparameter tuning
            save_splits: Whether to save splits to disk

        Returns:
            Nested dictionary with outer folds containing inner folds and test sets
        """
        print(f"=== Creating Nested Cross-Validation ===")
        print(f"Outer folds: {outer_folds}, Inner folds: {inner_folds}")

        # Outer loop for performance evaluation
        outer_skf = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=self.config['split']['random_state']
        )

        nested_splits = {}

        for outer_fold_idx, (outer_train_idx, outer_test_idx) in enumerate(
            outer_skf.split(records, records[target_col])):

            outer_train_data = records.iloc[outer_train_idx].reset_index(drop=True)
            outer_test_data = records.iloc[outer_test_idx].reset_index(drop=True)

            # Inner loop for hyperparameter tuning/model selection
            inner_skf = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=self.config['split']['random_state']
            )

            inner_folds_data = []
            adapted_inner_folds_for_validation = {}  # To hold data in format suitable for _validate_all_folds

            for inner_fold_idx, (inner_train_idx, inner_val_idx) in enumerate(
                inner_skf.split(outer_train_data, outer_train_data[target_col])):

                inner_train_fold = outer_train_data.iloc[inner_train_idx].reset_index(drop=True)
                inner_val_fold = outer_train_data.iloc[inner_val_idx].reset_index(drop=True)

                inner_folds_data.append({
                    'train': inner_train_fold,
                    'val': inner_val_fold
                })

                # Prepare data for validation (combine inner train+val as "train", keep inner val as "val", use outer test as "test")
                # This gives a representative view of one inner fold's data distribution
                adapted_inner_folds_for_validation[f'inner_fold_{inner_fold_idx + 1}'] = {
                    'train': inner_train_fold,
                        # pd.concat([inner_train_fold, inner_val_fold]).reset_index(drop=True),
                    # Combine for effective "training" view
                    'val': inner_val_fold,
                    'test': outer_test_data  # Outer test set is constant for this outer fold
                }

            nested_splits[f'outer_fold_{outer_fold_idx + 1}'] = {
                'inner_folds': inner_folds_data,
                'test': outer_test_data
            }

        # Validate the inner folds for this outer fold using _validate_all_folds
        print(f"\n--- Validating Outer Fold {outer_fold_idx + 1} Inner Folds ---")
        self._validate_all_folds(adapted_inner_folds_for_validation, target_col, min_class_samples=5)

        if save_splits:
            self._save_nested_cv_splits(nested_splits)

        return nested_splits

    def _save_nested_cv_splits(self, nested_splits: Dict):
        """Save nested cross-validation splits to disk."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Create directory for nested CV splits
        nested_dir = self.splits_dir / f"nested_cv_{timestamp}"
        nested_dir.mkdir(parents=True, exist_ok=True)

        split_info = {
            'timestamp': timestamp,
            'dataset': str(self.config['paths']['proc_gt']),
            'outer_folds': len(nested_splits),
            'inner_folds': len(nested_splits[list(nested_splits.keys())[0]]['inner_folds']),
            'folds': {}
        }

        # Save each outer fold
        for outer_fold_name, outer_fold_data in nested_splits.items():
            outer_fold_dir = nested_dir / outer_fold_name
            outer_fold_dir.mkdir(parents=True, exist_ok=True)

            # Save test set
            test_path = outer_fold_dir / "test.csv"
            outer_fold_data['test'].to_csv(test_path, index=False)

            fold_info = {
                'test': {
                    'file': str(test_path),
                    'size': len(outer_fold_data['test'])
                },
                'inner_folds': {}
            }

            # Save each inner fold
            for idx, inner_fold_data in enumerate(outer_fold_data['inner_folds']):
                inner_fold_name = f"inner_fold_{idx + 1}"
                inner_fold_dir = outer_fold_dir / inner_fold_name
                inner_fold_dir.mkdir(parents=True, exist_ok=True)

                # Save train and val sets
                train_path = inner_fold_dir / "train.csv"
                val_path = inner_fold_dir / "val.csv"

                inner_fold_data['train'].to_csv(train_path, index=False)
                inner_fold_data['val'].to_csv(val_path, index=False)

                fold_info['inner_folds'][inner_fold_name] = {
                    'train': {
                        'file': str(train_path),
                        'size': len(inner_fold_data['train'])
                    },
                    'val': {
                        'file': str(val_path),
                        'size': len(inner_fold_data['val'])
                    }
                }

            split_info['folds'][outer_fold_name] = fold_info

        # Save info file
        info_path = nested_dir / "nested_cv_info.json"
        with open(info_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        # Update latest file
        latest_path = self.splits_dir / "latest_nested_cv.json"
        with open(latest_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        print(f"\nNested CV splits saved to: {nested_dir}")
        return info_path

    ### random split for nested cv
    def create_custom_nested_cv(
        self,
        records: pd.DataFrame,
        time_col: str = 'date',
        target_col: str = 'label',
        train_date_ranges: List[Tuple[str, str]] = None,
        test_date_ranges: List[Tuple[str, str]] = None,
        # outer_folds: int = 3,
        inner_folds: int = 2,
        save_splits: bool = True
        ) -> Dict[str, Dict]:
        """
        Steps:
        1. sorted by date
        2. split into outer folds by date: first i as train set, the rest as test
        3. split into inner folds: StratifiedKFold for outer train

        Args:
            records
            time_col
            target_col
            train_date_ranges: e.g., [('2016-01-01', '2018-12-31'), ('2016-01-01', '2019-12-31')]
            test_date_ranges: e.g., [('2019-01-01', '2020-12-31'), ('2020-01-01', '2021-12-31')]
            inner_folds: count
            save_splits: T/F
        Returns:
            data splits of nested cv
        """

        print(f"=== Create custom nested CV ===")

        # sorted by time
        records_sorted = records.copy()
        records_sorted[time_col] = pd.to_datetime(records_sorted[time_col])
        records_sorted = records_sorted.sort_values(time_col).reset_index(drop=True)

        custom_nested_splits = {}
        outer_folds = len(train_date_ranges)
        print(f"#Outer folds: {outer_folds}, #inner folds: {inner_folds}")

        for outer_fold_idx in range(outer_folds):
            train_start, train_end = train_date_ranges[outer_fold_idx]
            test_start, test_end = test_date_ranges[outer_fold_idx]

            train_start_dt = pd.to_datetime(train_start)
            train_end_dt = pd.to_datetime(train_end)
            test_start_dt = pd.to_datetime(test_start)
            test_end_dt = pd.to_datetime(test_end)

            train_mask = (records_sorted[time_col] >= train_start_dt) & (records_sorted[time_col] <= train_end_dt)
            test_mask = (records_sorted[time_col] >= test_start_dt) & (records_sorted[time_col] <= test_end_dt)

            outer_train_data = records_sorted[train_mask].reset_index(drop=True)
            outer_test_data = records_sorted[test_mask].reset_index(drop=True)

            print(f"Outer fold {outer_fold_idx + 1}:")
            print(f"  Train period: {train_start} to {train_end}")
            print(f"  Test period: {test_start} to {test_end}")
            print(f"  Train size: {len(outer_train_data)}, Test size: {len(outer_test_data)}")

            inner_skf = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=self.config['split']['random_state']
            )

            inner_folds_data = []
            adapted_inner_folds_for_validation = {}

            for inner_fold_idx, (inner_train_idx, inner_val_idx) in enumerate(
                inner_skf.split(outer_train_data, outer_train_data[target_col])):

                inner_train_fold = outer_train_data.iloc[inner_train_idx].reset_index(drop=True)
                inner_val_fold = outer_train_data.iloc[inner_val_idx].reset_index(drop=True)

                inner_folds_data.append({
                    'train': inner_train_fold,
                    'val': inner_val_fold
                })

                adapted_inner_folds_for_validation[f'inner_fold_{inner_fold_idx + 1}'] = {
                    'train': inner_train_fold,
                    'val': inner_val_fold,
                    'test': outer_test_data
                }

            custom_nested_splits[f'outer_fold_{outer_fold_idx + 1}'] = {
                'inner_folds': inner_folds_data,
                'test': outer_test_data,
                'outer_train': outer_train_data
            }

            print(f"\n--- Outer fold {outer_fold_idx + 1} ---")
            self._validate_all_folds(adapted_inner_folds_for_validation, target_col, min_class_samples=5)

        if save_splits:
            self._save_custom_nested_cv_splits(custom_nested_splits, time_col)

        return custom_nested_splits

    def _save_custom_nested_cv_splits(self, nested_splits: Dict, time_col: str):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        nested_dir = self.splits_dir / f"custom_nested_cv_{timestamp}_{time_col}"
        nested_dir.mkdir(parents=True, exist_ok=True)

        split_info = {
            'timestamp': timestamp,
            'dataset': str(self.config['paths']['proc_gt']),
            'time_col': time_col,
            'outer_folds': len(nested_splits),
            'inner_folds': len(nested_splits[list(nested_splits.keys())[0]]['inner_folds']),
            'folds': {}
        }

        for outer_fold_name, outer_fold_data in nested_splits.items():
            outer_fold_dir = nested_dir / outer_fold_name
            outer_fold_dir.mkdir(parents=True, exist_ok=True)

            test_path = outer_fold_dir / "test.csv"
            outer_fold_data['test'].to_csv(test_path, index=False)

            train_path = outer_fold_dir / "outer_train.csv"
            outer_fold_data['outer_train'].to_csv(train_path, index=False)

            fold_info = {
                'test': {
                    'file': str(test_path),
                    'size': len(outer_fold_data['test'])
                },
                'outer_train': {
                    'file': str(train_path),
                    'size': len(outer_fold_data['outer_train'])
                },
                'inner_folds': {}
            }

            for idx, inner_fold_data in enumerate(outer_fold_data['inner_folds']):
                inner_fold_name = f"inner_fold_{idx + 1}"
                inner_fold_dir = outer_fold_dir / inner_fold_name
                inner_fold_dir.mkdir(parents=True, exist_ok=True)

                train_path = inner_fold_dir / "train.csv"
                val_path = inner_fold_dir / "val.csv"

                inner_fold_data['train'].to_csv(train_path, index=False)
                inner_fold_data['val'].to_csv(val_path, index=False)

                fold_info['inner_folds'][inner_fold_name] = {
                    'train': {
                        'file': str(train_path),
                        'size': len(inner_fold_data['train'])
                    },
                    'val': {
                        'file': str(val_path),
                        'size': len(inner_fold_data['val'])
                    }
                }

            split_info['folds'][outer_fold_name] = fold_info

        info_path = nested_dir / "nested_cv_info.json"
        with open(info_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        latest_path = self.splits_dir / "latest_custom_nested_cv.json"
        with open(latest_path, 'w') as f:
            json.dump(split_info, f, indent=2, default=str)

        print(f"\nNest CV saved at: {nested_dir}")
        return info_path


    def load_nested_cv_splits(self, fold_info_path: Optional[str] = None) -> Dict[str, Dict]:
        """
        Load nested cross-validation splits from disk.

        Args:
            fold_info_path: Path to the nested CV info JSON file

        Returns:
            Nested dictionary with loaded outer folds containing inner folds and test sets
        """
        if fold_info_path is None:
            fold_info_path = self.splits_dir / "latest_nested_cv.json"

        with open(fold_info_path, 'r') as f:
            split_info = json.load(f)

        nested_splits = {}

        for outer_fold_name, outer_fold_info in split_info['folds'].items():
            # Load test set
            test_data = pd.read_csv(outer_fold_info['test']['file'])
            outer_train_data = pd.read_csv(outer_fold_info['outer_train']['file'])

            # Load inner folds
            inner_folds_data = []
            for inner_fold_name, inner_fold_info in outer_fold_info['inner_folds'].items():
                train_data = pd.read_csv(inner_fold_info['train']['file'])
                val_data = pd.read_csv(inner_fold_info['val']['file'])

                inner_folds_data.append({
                    'train': train_data,
                    'val': val_data
                })

            nested_splits[outer_fold_name] = {
                'inner_folds': inner_folds_data,
                'test': test_data,
                'outer_train': outer_train_data
            }

        print(f"Load nested CV dataset splits: {split_info['timestamp']} "
              f"({split_info['outer_folds']} outer folds, {split_info['inner_folds']} inner folds)")
        return nested_splits


if __name__ == '__main__':
    config = create_default_config()
    splitter = MultiFoldDataSplitter(config)

    records = pd.read_csv(config['paths']['proc_gt'])

    if config['split']['use_multi_fold']:
        if config['split'].get('use_nested_cv', False): # Use nested cross-validation
            if config['split'].get('use_custom_nested_cv', False):
                custom_nested_splits = splitter.create_custom_nested_cv(
                    records,
                    time_col='date',
                    target_col='label',
                    train_date_ranges=[('2016-10-18', '2018-12-31'), ('2016-10-18', '2019-12-31'), ('2016-10-18', '2021-12-31')],
                    test_date_ranges=[('2019-01-01', '2024-03-25'), ('2020-01-01', '2024-03-25'), ('2022-01-01', '2024-03-25')],
                    inner_folds=2
                )
                print(f"\n Created #{len(custom_nested_splits)} outer folds ")
            else:
                nested_splits = splitter.create_nested_cross_validation(
                    records,
                    target_col='label',
                    outer_folds=config['split'].get('outer_folds', 5),
                    inner_folds=config['split'].get('inner_folds', 3)
                )
                print(f"\nCreated nested CV with {len(nested_splits)} outer folds")
        else:
            # Regular multi-fold cross-validation
            fold_splits = splitter.create_multi_fold_splits(
                records,
                target_col='label',
                time_col='date', # only for temporal split: year or date
                n_folds=config['split']['n_folds'],
                fold_strategy=config['split']['fold_strategy']
            )
            print(f"\nCreated #{len(fold_splits)} folds")

            # check the first fold
            first_fold_train = fold_splits['fold_1']['train']
            print(f"The first fold, train dataset size: {len(first_fold_train)}")

    else:
        # only one split
        splits = splitter.create_single_split(records, time_col='Year')
        print(f"The only one fold, train dataset size: {len(splits['train'])}")

