from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from src.evaluators.multifold_evaluator import MultiFoldModelEvaluator

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

def _generate_param_combinations(param_grid: Dict) -> List[Dict]:
    """Generate all combinations of hyperparameters"""
    import itertools

    keys = param_grid.keys()
    values = param_grid.values()
    combinations = list(itertools.product(*values))

    return [dict(zip(keys, combination)) for combination in combinations]


class NestedCVModelEvaluator(MultiFoldModelEvaluator):

    def __init__(self, config: Dict):
        super().__init__(config)
        self.config = config
        self.eval_dir = Path(config['paths']['eval_dir'])
        self.eval_dir.mkdir(parents=True, exist_ok=True)

        self.multifold_dir = self.eval_dir / "nestedcv_results"
        self.multifold_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_models_nested_cv(
            self,
            nested_splits: Dict[str, Dict],  # Changed parameter type
            models_config: Dict[str, Any],
            enable_xai: bool = False,
            load_existing: bool = False
    ) -> Dict[str, Dict[str, float]]:

        print(f"\n{'= ' *60}")
        mode = "Loading existing models" if load_existing else "Training new models"
        print(f"Start nested CV evaluation: {mode}")
        print(f"{'= ' *60}")

        all_model_results = {}

        for model_name, trainer_class in models_config.items():
            print(f"\n🔄 Model: {model_name}")
            print("-" * 40)
            model_type = model_name.split('_')[0]  # Extract model type
            outer_fold_results = []
            outer_fold_detailed_results = {}

            # Iterate through outer folds
            original_epochs = self.config['training']['epochs']
            for outer_fold_idx, (outer_fold_name, outer_fold_data) in enumerate(nested_splits.items(), 1):
                print(f"\n  📁 Outer Fold: {outer_fold_name} ({outer_fold_idx}/{len(nested_splits)})")
                self.config['training']['epochs'] = original_epochs

                if load_existing:
                    final_trainer = self._load_existing_model(trainer_class, model_name,
                                                        f"{outer_fold_name}_outer_train")
                    if final_trainer is None:
                        print(f"    ❌ No existing model found, skipping...")
                        continue
                else:
                    # 1. inter fold for hyperparameter search
                    best_params, best_epoch = self._search_hyperparameters_across_inner_folds(
                        trainer_class,
                        model_name,
                        outer_fold_data['inner_folds'],
                        outer_fold_name
                    )

                    # 2. best params for outer train
                    print(f"  🚀 Training model with best hyperparameters...")
                    updated_config = self.config.copy()
                    updated_config['models'][model_type].update(best_params)
                    if best_epoch is not None:
                        updated_config['training']['epochs'] = int(np.ceil(best_epoch))
                    else:
                        updated_config['training']['epochs'] = original_epochs
                    final_trainer = trainer_class(updated_config)
                    # Weights & Biases: one run per outer fold for training curves and test metrics
                    if WANDB_AVAILABLE and self.config.get('wandb', {}).get('enabled', False):
                        wandb.init(
                            project=self.config.get('wandb', {}).get('project', 'HABShield'),
                            entity=self.config.get('wandb', {}).get('entity'),
                            name=f"{model_name}_{outer_fold_name}",
                            config={k: v for k, v in updated_config.items() if k != 'wandb'},
                            reinit=True,
                        )
                    final_trainer.fit(outer_fold_data['outer_train'], fold_model_name=f"{model_name}_{outer_fold_name}_outer_train")
                    final_trainer.save_model(suffix=f"{model_name}_{outer_fold_name}_outer_train")

                # 3. evaluation for outer test
                outer_result, _ = self.evaluate_model(
                    final_trainer,
                    outer_fold_data['test'],
                    model_name=f"{model_name}_{outer_fold_name}_outer_train"
                )

                # Log test metrics to wandb for this fold
                if WANDB_AVAILABLE and self.config.get('wandb', {}).get('enabled', False) and wandb.run is not None:
                    wandb.log({f"test/{k}": v for k, v in outer_result.items()})
                    wandb.finish()

                outer_fold_results.append(outer_result)
                outer_fold_detailed_results[outer_fold_name] = outer_result

            # Compute statistics across outer folds
            avg_results = self._compute_fold_statistics(outer_fold_results, model_name)

            all_model_results[model_name] = {
                'average_metrics': avg_results,
                'fold_details': outer_fold_detailed_results,
            }

            self._save_multifold_results(model_name, all_model_results[model_name])

        self._generate_multifold_comparison_report(all_model_results)

        # Weights & Biases: log summary comparison table
        if WANDB_AVAILABLE and self.config.get('wandb', {}).get('enabled', False):
            comparison_data = []
            for mn, res in all_model_results.items():
                row = {'model': mn}
                for metric, stats in res['average_metrics'].items():
                    row[f"{metric}_mean"] = stats['mean']
                    row[f"{metric}_std"] = stats['std']
                comparison_data.append(row)
            summary_df = pd.DataFrame(comparison_data)
            wandb.init(
                project=self.config.get('wandb', {}).get('project', 'HABShield'),
                entity=self.config.get('wandb', {}).get('entity'),
                name="nested_cv_summary",
                config={k: v for k, v in self.config.items() if k != 'wandb'},
                reinit=True,
            )
            wandb.log({"comparison_table": wandb.Table(dataframe=summary_df)})
            if wandb.run is not None:
                for mn, res in all_model_results.items():
                    for metric, stats in res['average_metrics'].items():
                        wandb.run.summary[f"{mn}/{metric}_mean"] = stats['mean']
                        wandb.run.summary[f"{mn}/{metric}_std"] = stats['std']
            wandb.finish()

        return all_model_results

    def _search_hyperparameters_across_inner_folds(self, trainer_class, model_name: str, inner_folds: List[Dict], outer_fold_name: str):

        # Perform hyperparameter search
        print(f"    🔧 Performing hyperparameter search across inner folds...")
        # Determine search method
        search_method = self.config.get('hyperparameter_tuning', {}).get('search_method', 'grid_search')
        if search_method == 'random_search':
            best_params, best_avg_epoch = self._search_hyperparameters_random(
                trainer_class, model_name, inner_folds, outer_fold_name
            )
        else:  # Default to grid search
            best_params, best_avg_epoch = self._search_hyperparameters(
                trainer_class, model_name, inner_folds, outer_fold_name
            )

        return best_params, best_avg_epoch

    def _search_hyperparameters(self, trainer_class, model_name: str,
                                inner_folds: Dict, outer_fold_name: str, load_existing: bool = False) -> Tuple[Any, Dict]:
        """
        Perform hyperparameter search on inner fold data
        Returns best hyperparameters
        """
        search_space = self.config.get('hyperparameter_tuning', {}).get('search_space', {})
        model_type = model_name.split('_')[0]  # Extract model type

        if model_type not in search_space:
            # If no search space defined, use default parameters
            return self.config['models'].get(model_type, {}), self.config['models'][model_type].get('epochs', 10)

        # Generate parameter combinations
        param_grid = search_space[model_type]
        param_combinations = _generate_param_combinations(param_grid)

        best_score = -float('inf')
        best_params = self.config['models'].get(model_type, {})
        best_avg_epoch = None

        for params_idx, params in enumerate(param_combinations):
            print(f"      Testing parameter set {params_idx + 1}/{len(param_combinations)}: {params}")
            fold_scores = []
            fold_epochs = []

            # Process each inner fold for this combination of hyperparameters
            for inner_fold_idx, inner_fold_data in enumerate(inner_folds):
                inner_fold_name = f"inner_fold_{inner_fold_idx + 1}"
                print(f"    🔍 Inner Fold: {inner_fold_name}")

                temp_config = self.config.copy()
                for key, value in params.items():
                    if key in temp_config['models'][model_type]:
                        temp_config['models'][model_type][key] = value
                    elif key in temp_config['models'].get('datacube', {}):
                        temp_config['models']['datacube'][key] = value
                    elif key in temp_config['training']:
                        temp_config['training'][key] = value
                    else:
                        raise ValueError(f"Invalid parameter: {key}")

                trainer = trainer_class(temp_config)
                fold_model_name = f"{model_name}_{outer_fold_name}_{inner_fold_name}"
                # Start a wandb run for this inner-fold training so trainer can log (optional; one run per inner fold)
                if WANDB_AVAILABLE and self.config.get('wandb', {}).get('enabled', False):
                    wandb.init(
                        project=self.config.get('wandb', {}).get('project', 'HABShield'),
                        entity=self.config.get('wandb', {}).get('entity'),
                        name=f"{fold_model_name}_param_set_{params_idx + 1}",
                        config={k: v for k, v in temp_config.items() if k != 'wandb'},
                        reinit=True,
                    )
                best_epoch = trainer.fit(inner_fold_data['train'], inner_fold_data['val'], fold_index=inner_fold_idx, fold_model_name=fold_model_name)
                fold_epochs.append(best_epoch)
                if WANDB_AVAILABLE and wandb.run is not None:
                    wandb.finish()

                val_result, _ = self.evaluate_model(
                    trainer,
                    inner_fold_data['val'],
                    model_name=fold_model_name
                )

                # metric: f1
                score = val_result.get('f1', val_result.get('accuracy', 0))
                fold_scores.append(score)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            avg_score = sum(fold_scores) / len(fold_scores) if fold_scores else 0
            avg_epoch = sum(fold_epochs) / len(fold_epochs) if fold_epochs else None

            print(f"      Average validation score: {avg_score:.4f}")
            if avg_epoch is not None:
                print(f"      Average best epoch: {avg_epoch:.1f}")

            if avg_score > best_score:
                best_score = avg_score
                best_params = params
                best_avg_epoch = avg_epoch
                print(f"      🎯 New best score: {best_score:.4f}")

        print(f"    Best parameters found: {best_params}")
        print(f"    Best cross-validation score: {best_score:.4f}")
        print(f"    Best average epoch: {best_avg_epoch:.1f}") if best_avg_epoch is not None else print()

        return best_params, best_avg_epoch

    def _search_hyperparameters_random(self, trainer_class, model_name: str,
                                       inner_folds: Dict, outer_fold_name: str, load_existing: bool = False) -> Tuple[Any, Dict]:
        """
        Perform random hyperparameter search
        """
        search_space = self.config.get('hyperparameter_tuning', {}).get('search_space', {})
        model_type = model_name.split('_')[0]
        n_trials = self.config.get('hyperparameter_tuning', {}).get('n_trials', 10)

        if model_type not in search_space:
            return self.config['models'].get(model_type, {}), self.config['models'][model_name].get('epochs', 10)

        param_grid = search_space[model_type]
        best_score = -float('inf')
        best_params = self.config['models'].get(model_type, {})
        best_avg_epoch = None

        import random

        for trial_idx in range(n_trials):
            # Randomly sample parameters
            params = {}
            for key, values in param_grid.items():
                params[key] = random.choice(values)

            print(f"      Random trial {trial_idx + 1}/{n_trials}: {params}")

            fold_scores = []
            fold_epochs = []

            for inner_fold_idx, inner_fold_data in enumerate(inner_folds):
                inner_fold_name = f"inner_fold_{inner_fold_idx + 1}"
                print(f"    🔍 Inner Fold: {inner_fold_name}")

                # Train and evaluate model
                temp_config = self.config.copy()
                temp_config['models'][model_type].update(params)

                trainer = trainer_class(temp_config)
                best_epoch = trainer.fit(inner_fold_data['train'], inner_fold_data['val'])
                fold_epochs.append(best_epoch)

                val_result, _ = self.evaluate_model(
                    trainer,
                    inner_fold_data['val'],
                    model_name=f"hp_tuning_random_{outer_fold_name}_{inner_fold_name}_{trial_idx}"
                )

                score = val_result.get('f1', val_result.get('accuracy', 0))
                fold_scores.append(score)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            avg_score = sum(fold_scores) / len(fold_scores) if fold_scores else 0
            avg_epoch = sum(fold_epochs) / len(fold_epochs) if fold_epochs else None
            print(f"      Average validation score: {avg_score:.4f}")
            if avg_epoch is not None:
                print(f"      Average best epoch: {avg_epoch:.1f}")

            # update best params
            if avg_score > best_score:
                best_score = avg_score
                best_params = params
                best_avg_epoch = avg_epoch
                print(f"      🎯 New best score: {best_score:.4f}")

        print(f"    Best parameters found: {best_params}")
        print(f"    Best cross-validation score: {best_score:.4f}")
        print(f"    Best average epoch: {best_avg_epoch:.1f}") if best_avg_epoch is not None else print()

        return best_params, best_avg_epoch
