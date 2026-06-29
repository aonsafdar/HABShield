from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import torch

from src.evaluators.base_evaluator import BaseEvaluator


class MultiFoldModelEvaluator(BaseEvaluator):

    def __init__(self, config: Dict):
        self.config = config
        self.eval_dir = Path(config['paths']['eval_dir'])
        self.eval_dir.mkdir(parents=True, exist_ok=True)

        self.multifold_dir = self.eval_dir / "multifold_results"
        self.multifold_dir.mkdir(parents=True, exist_ok=True)

    def _load_existing_model(self, trainer_class, model_name: str, fold_name: str):
        model_dir = Path(self.config['paths']['model_dir']) / trainer_class.__name__.replace('Trainer', '')

        search_patterns = [
            f"*{model_name}*{fold_name}*",
            f"*{model_name}_{fold_name}*",
            f"{model_name}_{fold_name}*",
        ]

        for pattern in search_patterns:
            model_files = list(model_dir.glob(pattern + ".pth"))
            if model_files:
                trainer = trainer_class(self.config) if hasattr(trainer_class, '__call__') else trainer_class
                # priority: final model > best f1 = other checkpoints
                latest_model = max(model_files, key=lambda f: f.stat().st_mtime)
                print(f"    --------- Existing model: {latest_model}")
                trainer.load_model(latest_model)
                return trainer

        return None

    def evaluate_models_multifold(
            self,
            fold_splits: Dict[str, Dict[str, pd.DataFrame]],
            models_config: Dict[str, Any],
            enable_xai: bool = False,
            load_existing: bool = False
    ) -> Dict[str, Dict[str, float]]:

        print(f"\n{'='*60}")
        mode = "Loading existing models" if load_existing else "Training new models"
        print(f"Start multi-fold evaluation: {mode}, #({len(fold_splits)} folds)")
        print(f"{'='*60}")

        all_model_results = {}

        for model_name, trainer_class in models_config.items():
            print(f"\n🔄 Model: {model_name}")
            print("-" * 40)

            fold_results = []
            fold_detailed_results = {}
            fold_xai_results = []

            for fold_idx, (fold_name, splits) in enumerate(fold_splits.items(), 1):
                print(f"\n  📁 {fold_name} ({fold_idx}/{len(fold_splits)})")
                fold_model_name = f"_{model_name}_{fold_name}"

                if load_existing:
                    print(f"    🔄 Loading existing model: {fold_model_name}")
                    trainer = self._load_existing_model(trainer_class, model_name, fold_name)
                    if trainer is None:
                        print(f"    ❌ No existing model found for {fold_name}, skipping...")
                        continue
                else:
                    # create trainer instance
                    trainer = trainer_class
                    if hasattr(trainer_class, '__call__'):
                        trainer = trainer_class(self.config)

                    print(f"    Training...")
                    trainer.fit(splits['train'], splits['val'], fold_idx, fold_model_name)
                    trainer.save_model(suffix=fold_model_name)

                    torch.cuda.empty_cache()

                print(f"    Evaluating...")
                fold_result, predictions_dict = self.evaluate_model(
                    trainer,
                    splits['test'],
                    model_name=f"{model_name}_{fold_name}",
                    fold_idx=fold_idx,
                )

                fold_results.append(fold_result)
                fold_detailed_results[fold_name] = fold_result

            avg_results = self._compute_fold_statistics(fold_results, model_name)

            all_model_results[model_name] = {
                'average_metrics': avg_results,
                'fold_details': fold_detailed_results
            }

            self._save_multifold_results(model_name, all_model_results[model_name]) # json

        self._generate_multifold_comparison_report(all_model_results) # CSV

        return all_model_results


    def _compute_fold_statistics(self, fold_results: List[Dict], model_name: str) -> Dict[str, Dict[str, float]]:

        all_metrics = {}
        for result in fold_results:
            for metric, value in result.items():
                if metric not in all_metrics:
                    all_metrics[metric] = []
                all_metrics[metric].append(value)

        statistics = {}
        for metric, values in all_metrics.items():
            values = np.array(values)
            statistics[metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }

        print(f"\n  📊 {model_name} multifold statistics:")
        for metric, stats in statistics.items():
            print(f"    {metric:>15}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                  f"(Range: {stats['min']:.4f} - {stats['max']:.4f})")

        return statistics

    def _save_multifold_results(self, model_name: str, results: Dict):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')

        filtered_results = {
            k: v for k, v in results.items()
            if k not in ['average_feature_importance']
        }

        results_with_metadata = {
            'model': model_name,
            'timestamp': timestamp,
            'n_folds': len(results['fold_details']),
            'results': filtered_results
        }

        results_path = self.multifold_dir / f"{model_name}_multifold_{timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(results_with_metadata, f, indent=2)

    def _generate_multifold_comparison_report(self, all_results: Dict):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')

        comparison_data = []
        for model_name, results in all_results.items():
            row = {'model': model_name}
            avg_metrics = results['average_metrics']

            for metric, stats in avg_metrics.items():
                row[f"{metric}_mean"] = stats['mean']
                row[f"{metric}_std"] = stats['std']

            comparison_data.append(row)

        comparison_df = pd.DataFrame(comparison_data)

        print(f"\n{'='*60}")
        print("🏆 Multi-Fold Model Comparison Report")
        print(f"{'='*60}")

        key_metrics = ['accuracy', 'precision', 'recall', 'f1', 'auroc', 'auprc']
        display_cols = ['model']

        for metric in key_metrics:
            mean_col = f"{metric}_mean"
            std_col = f"{metric}_std"
            if mean_col in comparison_df.columns:
                display_cols.extend([mean_col, std_col])

        display_df = comparison_df[display_cols].round(4)
        print(display_df.to_string(index=False))

        for model_name, results in all_results.items():
            if 'average_feature_importance' in results and results['average_feature_importance'] is not None:
                print(f"\n{'=' * 60}")
                print("🏆 Top Features by Model (Average Importance)")
                print(f"{'=' * 60}")

                print(f"\n{model_name} - Top 10 Features:")
                top_features = results['average_feature_importance'].head(10)
                for _, row in top_features.iterrows():
                    print(f"  {row['feature']}: {row['mean']:.4f} ± {row['std']:.4f}")

        self._update_global_comparison(comparison_df, timestamp)

    def _update_global_comparison(self, new_results: pd.DataFrame, timestamp: str):
        global_comparison_path = self.eval_dir / "global_multifold_comparison.csv"

        new_results_with_time = new_results.copy()
        new_results_with_time.insert(1, 'timestamp', timestamp)

        if global_comparison_path.exists():
            existing_data = pd.read_csv(global_comparison_path)
            combined_data = pd.concat([existing_data, new_results_with_time], ignore_index=True)
            combined_data.to_csv(global_comparison_path, index=False)
            print(f"\n📝 Updated global comparison file: {global_comparison_path}")
        else:
            new_results_with_time.to_csv(global_comparison_path, index=False)
            print(f"\n📝 Created new global comparison file: {global_comparison_path}")

