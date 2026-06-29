import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.combine import SMOTETomek
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score
)
import lightgbm as lgb


class BaseTrainer:
    def __init__(self, config: Dict, model_name: str):
        self.config = config
        self.model_name = model_name
        self.model = None
        self.is_fitted = False

        self.output_dir = Path(config['paths']['model_dir']) / model_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def prepare_features(self, records: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Specialized in subclass to prepare features for training: multimodal input data
        """
        raise NotImplementedError("Subclasses need to implement prepare_features")

    def fit(self, train_records: pd.DataFrame, val_records: pd.DataFrame = None):
        raise NotImplementedError("Subclasses need to implement fit")

    def predict(self, test_records: pd.DataFrame) -> Dict[str, np.ndarray]:
        raise NotImplementedError("Subclasses need to implement predict")

    def save_model(self, suffix: str = ""):

        if not self.is_fitted:
            raise ValueError("Training not built")

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = self.output_dir / f"model_{timestamp}{suffix}.pkl"

        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        print(f"Save model to: {model_path}")
        return model_path

    def load_model(self, model_path: str):

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        self.is_fitted = True
        print(f"Load model from: {model_path}")


class TabularTrainer(BaseTrainer):
        """
        For RF, LightGBM
        """

        def __init__(self, config: Dict, model_name: str):
            super().__init__(config, model_name)
            self.scaler = None  # save scaler
            self.feature_names_for_scaling = None  # keep feature names for scaling

        def prepare_features(self, records: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:

            print("=== Prepare features ===")

            exclude_cols = {
                'LABEL', 'uid'
            }

            available_cols = set(records.columns)
            print(f"Dataset columns: #{len(available_cols)}, {sorted(list(available_cols))}")

            # check label column
            label_like_cols = [col for col in available_cols
                               if any(keyword in col.lower() for keyword in
                                      ['label'])]

            if label_like_cols:
                exclude_cols.update(label_like_cols)
                print(f"⚠️ Warning: found label-like column(s): {label_like_cols}; then exclude {exclude_cols}")

            # === Feature grouping ===

            # 1. categorical
            categorical_features = []
            categorical_cols = ['Month', 'Year', 'Day of Week']
            for col in categorical_cols:
                if col in available_cols and col not in exclude_cols:
                    categorical_features.append(col)

            # 2. geographic
            geo_features = []
            geo_cols = ['LATITUDE', 'LONGITUDE']
            for col in geo_cols:
                if col in available_cols and col not in exclude_cols:
                    geo_features.append(col)

            # 3. statistical
            statistical_features = []
            stat_pattern_cols = [
                'DEM_std', 'DEM_mean', 'DEM_median', 'altitude',
                # climate
                'TMP_mean', 'TMP_std', 'TMP_first7_mean', 'TMP_first7_std',
                'GUST_mean', 'GUST_std', 'SNOWC_mean', 'SNOWC_std',
                'HGT_mean', 'HGT_std', 'CRAIN_mean', 'CRAIN_std',
                # satellite
                # 'Aerosols_mean', 'Aerosols_std', 'Aerosols_median',
                # 'Blue_mean', 'Blue_std', 'Blue_median',
                # 'Green_mean', 'Green_std', 'Green_median',
                # 'Red_mean', 'Red_std', 'Red_median',
                # 'NIR_mean', 'NIR_std', 'NIR_median',
                # 'SWIR1_mean', 'SWIR1_std', 'SWIR1_median',
                # 'SWIR2_mean', 'SWIR2_std', 'SWIR2_median',
                # 'NDVI', 'GB_ratio', 'GR_ratio'
            ]

            for col in stat_pattern_cols:
                if col in available_cols and col not in exclude_cols:
                    statistical_features.append(col)

            # 4. others
            other_numeric_features = []
            for col in available_cols:
                if (col not in exclude_cols and
                        col not in categorical_features and
                        col not in geo_features and
                        col not in statistical_features and
                        pd.api.types.is_numeric_dtype(records[col])):
                    other_numeric_features.append(col)

            # 5. Merge & check
            # all_features = categorical_features + geo_features + statistical_features + other_numeric_features
            all_features = categorical_features + statistical_features

            if not all_features:
                raise ValueError("❌ No available feature found")

            print(f"✅ Feature category:")
            print(f"  Categorical ({len(categorical_features)}): {categorical_features}")
            print(f"  Geographic ({len(geo_features)}): {geo_features}")
            print(f"  Statisticsal ({len(statistical_features)}): #{len(statistical_features)}, {statistical_features}")
            print(f"  Others ({len(other_numeric_features)}): {other_numeric_features}")
            print(f"🚩🚩🚩  Total features: #{len(all_features)}, {all_features}")

            # === Feature engineering ===
            feature_data = records[all_features].copy()

            # if categorical_features:
            #     feature_data = self._engineer_categorical_features(feature_data, categorical_features)

            # if geo_features:
            #     feature_data = self._engineer_geo_features(feature_data, geo_features)

            # if statistical_features:
            #     feature_data = self._engineer_statistical_features(feature_data, statistical_features)

            # feature_data = self._create_interaction_features(feature_data, categorical_features, statistical_features)

            # === Feature selection & cleaning ===
            # feature_data = self._clean_features(feature_data) # cuz no infinity, nan, etc.

            # === Scale features ===
            X_scaled, feature_names = self._scale_features_noCircular(feature_data, categorical_features) # TODO not use circular feature

            #  for Feature Importance
            self.feature_names = feature_names

            y = records['LABEL'].values

            print(f"✅ Final input shape: {X_scaled.shape}")
            X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)
            with pd.option_context('display.max_columns', None):
                print("Feature statistics:")
                print(X_scaled_df.describe().round(4))
            print(f"✅ Label distribution: {np.bincount(y)}")

            return X_scaled, y

        def _engineer_categorical_features_drop(self, data: pd.DataFrame, categorical_features: List[str]) -> pd.DataFrame:
            print("Process categorical features...")
            columns_to_drop = []

            for col in categorical_features:
                if col == 'Month':
                    data[f'{col}_sin'] = np.sin(2 * np.pi * data[col] / 12)
                    data[f'{col}_cos'] = np.cos(2 * np.pi * data[col] / 12)
                    columns_to_drop.append(col)
                elif col == 'Day of Week':
                    data[f'{col}_sin'] = np.sin(2 * np.pi * data[col] / 7)
                    data[f'{col}_cos'] = np.cos(2 * np.pi * data[col] / 7)
                    columns_to_drop.append(col)
                # keep initial categorical feature for later normalization

            if columns_to_drop:
                data.drop(columns=columns_to_drop, inplace=True)
                print(f"Removed original circular features: {columns_to_drop}")

            return data

        def _engineer_categorical_features(self, data: pd.DataFrame, categorical_features: List[str]) -> pd.DataFrame:
            print("Process categorical features...")

            for col in categorical_features:
                if col == 'Month':
                    data[f'{col}_sin'] = np.sin(2 * np.pi * data[col] / 12)
                    data[f'{col}_cos'] = np.cos(2 * np.pi * data[col] / 12)
                elif col == 'Day of Week':
                    data[f'{col}_sin'] = np.sin(2 * np.pi * data[col] / 7)
                    data[f'{col}_cos'] = np.cos(2 * np.pi * data[col] / 7)
                # keep initial categorical feature for later normalization
            return data

        def _engineer_geo_features(self, data: pd.DataFrame, geo_features: List[str]) -> pd.DataFrame:
            print("Process geographic features...")
            return data

        def _engineer_statistical_features(self, data: pd.DataFrame, statistical_features: List[str]) -> pd.DataFrame:
            print("Process statistical features...")

            feature_groups = {}

            for col in statistical_features:
                # find feature name without suffix: mean, std, median
                base_name = col.split('_')[0]
                if base_name not in feature_groups:
                    feature_groups[base_name] = []
                feature_groups[base_name].append(col)

            # Create new features
            for base_name, group_cols in feature_groups.items():
                if len(group_cols) >= 2:
                    # coefficient of variation
                    mean_col = f'{base_name}_mean'
                    std_col = f'{base_name}_std'

                    if mean_col in group_cols and std_col in group_cols:
                        mean_vals = data[mean_col].replace(0, np.nan)
                        data[f'{base_name}_cv'] = data[std_col] / mean_vals
                        data[f'{base_name}_cv'] = data[f'{base_name}_cv'].fillna(0)

                    # add skewness if having median
                    median_col = f'{base_name}_median'
                    if mean_col in group_cols and median_col in group_cols:
                        data[f'{base_name}_skewness'] = (data[mean_col] - data[median_col]) / (data[std_col] + 1e-8)

            # 波段比率特征（如果存在光谱数据）
            # spectral_bands = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
            # available_bands = [band for band in spectral_bands if f'{band}_mean' in statistical_features]
            #
            # if len(available_bands) >= 2:
            #     # 创建常用的光谱指数
            #     if 'NIR_mean' in data.columns and 'Red_mean' in data.columns:
            #         # 增强型NDVI
            #         data['Enhanced_NDVI'] = (data['NIR_mean'] - data['Red_mean']) / (
            #                     data['NIR_mean'] + data['Red_mean'] + 1e-8)
            #
            #     # 创建波段比率矩阵
            #     for i, band1 in enumerate(available_bands):
            #         for band2 in available_bands[i + 1:]:
            #             col1, col2 = f'{band1}_mean', f'{band2}_mean'
            #             if col1 in data.columns and col2 in data.columns:
            #                 data[f'{band1}_{band2}_ratio'] = data[col1] / (data[col2] + 1e-8)

            return data

        def _create_interaction_features(self, data: pd.DataFrame, categorical_features: List[str],
                                         statistical_features: List[str]) -> pd.DataFrame:
            print("Create intersetion features...")

            # to avoid feature explosion, only create interaction features for important features
            important_continuous = []

            key_features = ['NDVI', 'TMP_mean', 'altitude', 'LATITUDE', 'LONGITUDE']
            for feat in key_features:
                if feat in data.columns:
                    important_continuous.append(feat)

            # Seasonal interaction
            if 'Month' in categorical_features:
                for cont_feat in important_continuous:
                    if cont_feat in data.columns:
                        data[f'{cont_feat}_seasonal'] = data[cont_feat] * np.sin(2 * np.pi * data['Month'] / 12)

            return data

        def _clean_features(self, data: pd.DataFrame) -> pd.DataFrame:
            print("Cleaning features...")

            data = data.replace([np.inf, -np.inf], np.nan)

            nan_counts = data.isnull().sum()
            high_nan_cols = nan_counts[nan_counts > len(data) * 0.5].index.tolist()

            if high_nan_cols:
                print(f" delete high NaN columns over 50%: {high_nan_cols}")
                data = data.drop(columns=high_nan_cols)

            # fill missing values with median or mode
            for col in data.columns:
                if data[col].isnull().any():
                    if pd.api.types.is_numeric_dtype(data[col]):
                        data[col] = data[col].fillna(data[col].median())
                    else:
                        data[col] = data[col].fillna(data[col].mode()[0] if not data[col].mode().empty else 0)

            # remove constant columns
            constant_cols = []
            for col in data.columns:
                if data[col].nunique() <= 1:
                    constant_cols.append(col)

            if constant_cols:
                print(f"removing constant columns: {constant_cols}")
                data = data.drop(columns=constant_cols)

            return data

        def _scale_features_noCircular(self, data: pd.DataFrame, categorical_features: List[str]) -> Tuple[np.ndarray, List[str]]:
            print("Scaling features...")

            feature_names = data.columns.tolist()

            # divide features into numeric and categorical
            numeric_features = [col for col in feature_names if col not in categorical_features]
            categorical_in_data = [col for col in categorical_features if col in feature_names]

            # initialize scaled matrix
            X_scaled = np.zeros((len(data), len(feature_names)))

            if numeric_features:
                self.scaler = RobustScaler()  # more robust to outliers
                X_numeric = self.scaler.fit_transform(data[numeric_features])
                numeric_indices = [i for i, col in enumerate(feature_names) if col in numeric_features]
                X_scaled[:, numeric_indices] = X_numeric
                self.feature_names_for_scaling = numeric_features

            if categorical_in_data:
                for i, col in enumerate(categorical_in_data):
                    col_idx = feature_names.index(col)
                    X_scaled[:, col_idx] = data[col].values

            print(f"Scaled: #{len(numeric_features)} numeric features, #{len(categorical_in_data)} categorical features")

            return X_scaled, feature_names

        def _scale_features(self, data: pd.DataFrame, categorical_features: List[str]) -> Tuple[np.ndarray, List[str]]:
            print("Scaling features...")

            feature_names = data.columns.tolist()

            #### consider circular
            circular_encoded_features = []
            for col in categorical_features:
                if col == 'Month':
                    circular_encoded_features.extend([f'{col}_sin', f'{col}_cos'])
                elif col == 'Day of Week':
                    circular_encoded_features.extend([f'{col}_sin', f'{col}_cos'])

            remaining_categorical = [col for col in categorical_features
                                     if col not in ['Month', 'Day of Week']]

            numeric_features = [col for col in feature_names
                                if col not in remaining_categorical and col not in circular_encoded_features]

            print(f"To scale features, feature types:")
            print(f"  Numeric features: {len(numeric_features)}")
            print(f"  Circular encoded features: {len(circular_encoded_features)}")
            print(f"  Other categorical features: {len(remaining_categorical)}")

            # initialize scaled matrix
            X_scaled = np.zeros((len(data), len(feature_names)))

            if numeric_features:
                scaler = RobustScaler()  # more robust to outliers
                X_numeric = scaler.fit_transform(data[numeric_features])
                numeric_indices = [i for i, col in enumerate(feature_names) if col in numeric_features]
                X_scaled[:, numeric_indices] = X_numeric

            # 循环编码特征通常不需要缩放，但可以标准化到[-1,1]范围
            if circular_encoded_features:
                for feat in circular_encoded_features:
                    if feat in feature_names:
                        col_idx = feature_names.index(feat)
                        X_scaled[:, col_idx] = data[feat].values  # 保持原始值（已经是-1到1之间）

            # 其他分类特征
            if remaining_categorical:
                for col in remaining_categorical:
                    if col in feature_names:
                        col_idx = feature_names.index(col)
                        X_scaled[:, col_idx] = data[col].values

            return X_scaled, feature_names

        def _validate_features(self, X: np.ndarray, feature_names: List[str]):
            print("\n=== Validate features ===")

            for i, name in enumerate(feature_names):
                col_data = X[:, i]
                min_val, max_val = col_data.min(), col_data.max()
                std_val = col_data.std()

                # Check outliers
                if std_val == 0:
                    print(f"⚠️  {name}: constant (value={min_val})")
                elif abs(max_val) > 1e6 or abs(min_val) > 1e6:
                    print(f"⚠️  {name}: large range [{min_val:.2e}, {max_val:.2e}]")

            # Check feature correlation
            if X.shape[1] > 1:
                correlation_matrix = np.corrcoef(X.T)
                high_corr_pairs = []

                for i in range(len(feature_names)):
                    for j in range(i + 1, len(feature_names)):
                        corr = correlation_matrix[i, j]
                        if abs(corr) > 0.95:  # highly related
                            high_corr_pairs.append((feature_names[i], feature_names[j], corr))

                if high_corr_pairs:
                    print("⚠️  highly correlated feature pairs:")
                    for feat1, feat2, corr in high_corr_pairs[:5]:
                        print(f"    {feat1} <-> {feat2}: {corr:.3f}")


class RandomForestTrainer(TabularTrainer):

    def __init__(self, config: Dict):
        super().__init__(config, "RandomForest")
        self.feature_names = None

    def fit(self, train_records: pd.DataFrame, val_records: pd.DataFrame = None, fold_index = 99, fold_model_name = ''):
        print("===⏳ Training RF ===")

        X_train, y_train = self.prepare_features(train_records)

        # Check imbalance
        pos_count = np.sum(y_train)
        neg_count = len(y_train) - pos_count
        imbalance_ratio = neg_count / pos_count if pos_count > 0 else float('inf')

        print(f"Train dataset: negative={neg_count}, positive={pos_count}, imbalance_ratio={imbalance_ratio:.1f}:1")

        X_balanced, y_balanced = self._apply_balancing_strategy(X_train, y_train)  #### <<<< balance strategy here

        # RF parameter to handle class imbalance, see below
        pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
        print(f"Class weight for positive: {pos_weight:.2f}")

        self.model = RandomForestClassifier(
            n_estimators=self.config['models']['rf']['n_estimators'],
            max_depth=self.config['models']['rf']['max_depth'],
            class_weight={0: 1.0, 1: pos_weight},  # class weights to handle class imbalance TODO
            random_state=42,
            n_jobs=-1,
            min_samples_split=5,
            min_samples_leaf=2,
            bootstrap=True,
            oob_score=True  # use out-of-bag samples to estimate R^2 TODO
        )

        self.model.fit(X_balanced, y_balanced) # changed into X_balanced, y_balanced
        self.is_fitted = True

        print(f"OOB Score: {self.model.oob_score_:.4f}")

        # self._print_feature_importance()

        # having validation data, evaluate model performance
        if val_records is not None:
            self._optimize_threshold(val_records)     #### <<<< optimize threshold here
            val_results = self.predict(val_records)
            val_auprc = average_precision_score(val_records['LABEL'], val_results['probabilities'])
            val_auroc = roc_auc_score(val_records['LABEL'], val_results['probabilities'])
            print(f"Validation results: AUPRC: {val_auprc:.4f}, AUROC: {val_auroc:.4f}")

            val_precision = np.mean(val_results['predictions'] == val_records['LABEL'].values)
            pos_pred_count = np.sum(val_results['predictions'])

            print(f"Validation analysis:")
            print(f"  Precision: {val_precision:.4f}")
            print(f"  AUPRC: {val_auprc:.4f}, AUROC: {val_auroc:.4f}")
            print(f"  # positive predictions: {pos_pred_count}")
            print(f"  Optimal threshold: {self.best_threshold:.4f}")

        print("RF training finished.")

    def _apply_balancing_strategy(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        strategy = self.config.get('balancing', {}).get('strategy', 'class_weight')

        if strategy == 'oversample':
            return self._oversample_data(X_train, y_train)
        elif strategy == 'smote':
            return self._smote_data(X_train, y_train)
        elif strategy == 'combined':
            return self._combined_sampling(X_train, y_train)
        else:
            print("Using class weight as balancing strategy")
            return X_train, y_train

    def _oversample_data(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

        oversample = RandomOverSampler(sampling_strategy='auto', random_state=42)
        X_balanced, y_balanced = oversample.fit_resample(X_train, y_train)

        print(f"After oversampling: {X_balanced.shape[0]} samples")
        print(f"New class distribution: {np.bincount(y_balanced)}")

        return X_balanced, y_balanced

    def _smote_data(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        try:
            min_samples = np.min(np.bincount(y_train))
            if min_samples < 6:  # at least 6 samples
                print("Warning: few samples for SMOTE, using random oversampling")
                return self._oversample_data(X_train, y_train)

            smote = SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=min(5, min_samples-1))
            X_balanced, y_balanced = smote.fit_resample(X_train, y_train)

            print(f"After SMOTE : {X_balanced.shape[0]} samples")
            print(f"New class distribution: {np.bincount(y_balanced)}")

            return X_balanced, y_balanced

        except Exception as e:
            print(f"SMOTE Error: {e}, using random oversampling")
            return self._oversample_data(X_train, y_train)

    def _combined_sampling(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        try:

            min_samples = np.min(np.bincount(y_train))
            if min_samples < 6:
                return self._oversample_data(X_train, y_train)

            combined = SMOTETomek(sampling_strategy='auto', random_state=42)
            X_balanced, y_balanced = combined.fit_resample(X_train, y_train)

            print(f"After SMOTE + TomekLinks: {X_balanced.shape[0]} samples")
            print(f"New class distribution: {np.bincount(y_balanced)}")

            return X_balanced, y_balanced

        except Exception as e:
            print(f"SMOTE + TomekLinks Error: {e}, using random oversampling")
            return self._oversample_data(X_train, y_train)

    def _optimize_threshold(self, val_records: pd.DataFrame):
        """for improving precision"""
        print("\n⏭️ Optimizing threshold using validation data:")
        X_val, y_val = self.prepare_features(val_records)
        y_prob = self.model.predict_proba(X_val)[:, 1]

        thresholds = np.arange(0.1, 0.9, 0.05)
        best_f1 = 0
        best_threshold = 0.5

        print("threshold   precision   recall   F1")

        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)

            if np.sum(y_pred) > 0:  # at least one positive prediction
                precision = precision_score(y_val, y_pred, zero_division=0)
                recall = recall_score(y_val, y_pred, zero_division=0)
                f1 = f1_score(y_val, y_pred, zero_division=0)

                print(f"{threshold:.2f}        {precision:.3f}        {recall:.3f}        {f1:.3f}")

                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold

        self.best_threshold = best_threshold
        print(f"Optimal threshold: {best_threshold:.3f} (F1={best_f1:.3f})")

    def predict(self, test_records: pd.DataFrame) -> Dict[str, np.ndarray]:

        if not self.is_fitted:
            raise ValueError("Not trained, call fit() first")

        print("Predicting using testing data...")
        X_test, y_true = self.prepare_features(test_records)

        # predict probabilities
        y_prob = self.model.predict_proba(X_test)[:, 1]

        # switch to optimal threshold if available
        y_pred = (y_prob >= self.best_threshold).astype(int)

        pred_pos_count = np.sum(y_pred)
        true_pos_count = np.sum(y_true)

        print(f"\nPrediction results:")
        print(f"True positive count: {true_pos_count}")
        print(f"Predicted positive count: {pred_pos_count}")
        print(f"Prediction threshold: {self.best_threshold:.3f}")
        print(f"Probability range: min={y_prob.min():.3f}, max={y_prob.max():.3f}, mean={y_prob.mean():.3f}")

        return {
            'predictions': y_pred,
            'probabilities': y_prob,
            'true_labels': y_true
        }

    def _print_feature_importance(self, top_k: int = 20):
        if self.feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.model.feature_importances_))]
        else:
            feature_names = self.feature_names

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\nTop {top_k} key features: ")
        print(importance_df.head(top_k).to_string(index=False))

        importance_path = self.output_dir / "feature_importance.csv"
        importance_df.to_csv(importance_path, index=False)

        return importance_df


class LightGBMTrainer(TabularTrainer):

    def __init__(self, config: Dict):
        super().__init__(config, "LightGBM")
        self.feature_names = None

    def fit(self, train_records: pd.DataFrame, val_records: pd.DataFrame = None, fold_index = 99, fold_model_name = ''):
        print("===⏳ Training LightGBM ===")

        X_train, y_train = self.prepare_features(train_records)

        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': self.config['models']['lgb']['num_leaves'],
            'learning_rate': self.config['models']['lgb']['learning_rate'],
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': 0,
            'is_unbalance': True  # to handle class imbalance
        }

        train_data = lgb.Dataset(X_train, label=y_train)

        valid_sets = [train_data] # initialize validation set
        valid_names = ['train']
        if val_records is not None:
            print("\nUsing validation data ...")
            X_val, y_val = self.prepare_features(val_records)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            valid_sets.append(val_data)
            valid_names.append('valid')

        self.model = lgb.train(
            params,
            train_data,
            valid_sets=valid_sets,
            valid_names=valid_names,
            num_boost_round=self.config['models']['lgb']['num_boost_round'],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
        )

        self.is_fitted = True

        # self._print_feature_importance()

        print("LightGBM training finished.")

    def predict(self, test_records: pd.DataFrame) -> Dict[str, np.ndarray]:

        if not self.is_fitted:
            raise ValueError("Not trained, call fit() first")

        X_test, y_true = self.prepare_features(test_records)

        y_prob = self.model.predict(X_test, num_iteration=self.model.best_iteration)
        y_pred = (y_prob >= 0.5).astype(int)

        return {
            'predictions': y_pred,
            'probabilities': y_prob,
            'true_labels': y_true
        }

    def _print_feature_importance(self, top_k: int = 20):

        importance = self.model.feature_importance(importance_type='gain')

        if self.feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importance))]
        else:
            feature_names = self.feature_names

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        print(f"\nTop {top_k} key features: ")
        print(importance_df.head(top_k).to_string(index=False))

        importance_path = self.output_dir / "feature_importance.csv"
        importance_df.to_csv(importance_path, index=False)

        return importance_df
