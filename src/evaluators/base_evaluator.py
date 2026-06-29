import datetime
import json
from typing import Dict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')  # non-GUI backend
from matplotlib import pyplot as plt
import seaborn as sns

from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve, confusion_matrix
from src.models import BaseTrainer

class BaseEvaluator:
    def __init__(self, config: Dict):
        self.config = config
        self.eval_dir = Path(config['paths']['eval_dir'])
        self.eval_dir.mkdir(parents=True, exist_ok=True)

    def _compute_metrics(self, y_true, y_pred, y_prob) -> Dict[str, float]:

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            balanced_accuracy_score
        )

        # Check if there are only one class
        unique_classes = np.unique(y_true)

        metrics = {}

        metrics['accuracy'] = accuracy_score(y_true, y_pred)

        if len(unique_classes) > 1:
            # check if multi-label classification
            if y_true.ndim > 1 and y_true.shape[1] > 1:  # multi-label
                metrics['precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
                metrics['recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
                metrics['f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
                # balanced_accuracy_score unsupported
                metrics['balanced_accuracy'] = metrics['accuracy']
            else:  # binary or multiclass classification
                metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
                metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
                metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
                metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)

            # AUPRC & AUROC require probabilities for each class
            try:
                metrics['auprc'] = average_precision_score(y_true, y_prob)
            except ValueError as e:
                print(f"Warning: cannot compute AUPRC - {e}")
                metrics['auprc'] = 0.0

            try:
                metrics['auroc'] = roc_auc_score(y_true, y_prob)
            except ValueError as e:
                print(f"Warning: Cannot compute AUROC - {e}")
                metrics['auroc'] = 0.5  # like a coin flip
        else:
            single_class = unique_classes[0]
            print(f"Warning: test set contains only class {single_class}")

            metrics['precision'] = 1.0 if single_class == 1 else 0.0
            metrics['recall'] = 1.0 if single_class == 1 else 0.0
            metrics['f1'] = 1.0 if single_class == 1 else 0.0
            metrics['balanced_accuracy'] = 0.5  # cannot determine
            metrics['auprc'] = single_class  # full positive: 1，otherwise: 0
            metrics['auroc'] = 0.5  # cannot determine

        print("\nEvaluation metrics:")
        for metric, value in metrics.items():
            status = ""
            if metric in ['auprc', 'auroc'] and len(unique_classes) == 1:
                status = " (Only one class，metrics cannot be accurately computed)"
            print(f"  {metric:>15}: {value:.4f}{status}")

        return metrics

    def _plot_results(self, y_true, y_pred, y_prob, model_name):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        unique_classes = np.unique(y_true)

        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')

        if len(unique_classes) > 1:
            # ROC
            try:
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                auroc = roc_auc_score(y_true, y_prob)
                axes[0, 1].plot(fpr, tpr, label=f'ROC (AUC={auroc:.3f})')
                axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
                axes[0, 1].set_xlabel('False Positive Rate')
                axes[0, 1].set_ylabel('True Positive Rate')
                axes[0, 1].set_title('ROC Curve')
                axes[0, 1].legend()
            except ValueError:
                axes[0, 1].text(0.5, 0.5, 'ROC cannot compute \n(only one class)',
                                ha='center', va='center', transform=axes[0, 1].transAxes)
                axes[0, 1].set_title('ROC Curve (Cannot compute)')

            # PR curve
            try:
                precision, recall, _ = precision_recall_curve(y_true, y_prob)
                auprc = average_precision_score(y_true, y_prob)
                axes[1, 0].plot(recall, precision, label=f'PR (AUC={auprc:.3f})')
                axes[1, 0].set_xlabel('Recall')
                axes[1, 0].set_ylabel('Precision')
                axes[1, 0].set_title('Precision-Recall Curve')
                axes[1, 0].legend()
            except ValueError:
                axes[1, 0].text(0.5, 0.5, 'PR cannot compute \n(only one class)',
                                ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('PR Curve (cannot compute)')
        else:
            single_class = unique_classes[0]

            axes[0, 1].text(0.5, 0.5, f'ROC cannot compute\n test set contains only class {single_class}',
                            ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('ROC Curve (only 1 class)')

            axes[1, 0].text(0.5, 0.5, f'PR cannot compute\ntest set contains only class {single_class}',
                            ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('PR Curve (only 1 class)')

        if len(unique_classes) > 1:
            axes[1, 1].hist(y_prob[y_true == 0], alpha=0.5, label='Negative', bins=20, color='red')
            axes[1, 1].hist(y_prob[y_true == 1], alpha=0.5, label='Positive', bins=20, color='blue')
            axes[1, 1].legend()
        else:
            axes[1, 1].hist(y_prob, alpha=0.7, bins=20, color='gray')
            axes[1, 1].set_title(f'Probability Distribution (only 1 class {unique_classes[0]})')

        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Count')
        if len(unique_classes) > 1:
            axes[1, 1].set_title('Prediction Distribution')

        plt.suptitle(f'Model Evaluation: {model_name}')
        plt.tight_layout()

        plot_path = self.eval_dir / f"{model_name}_evaluation.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        # plt.show()
        plt.close()

    def _save_results(self, metrics: Dict, model_name: str):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')

        results = {
            'model': model_name,
            'timestamp': timestamp,
            'metrics': metrics
        }

        results_path = self.eval_dir / f"{model_name}_results_{timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

    def evaluate_model(
            self,
            trainer: BaseTrainer,
            test_records: pd.DataFrame,
            model_name: str = None,
            fold_idx: int = None
    ) -> Dict[str, float]:

        if model_name is None:
            model_name = trainer.model_name

        print(f"\n\n=== 📊 Evaluating model: {model_name} ===")

        results = trainer.predict(test_records, fold_idx, model_name)
        torch.cuda.empty_cache()

        #y_true = test_records['LABEL'].values if 'LABEL' in test_records.columns else test_records['label'].values
        y_true = results['true_labels']
        y_pred = results['predictions']
        y_prob = results['probabilities']

        metrics = self._compute_metrics(y_true, y_pred, y_prob)

        # skip plotting and generate single-fold report only if model is multifold
        # self._plot_results(y_true, y_pred, y_prob, model_name)

        is_multifold = any(pattern in model_name for pattern in ['_fold_', '_outer_fold_', '_inner_fold_'])
        if not is_multifold:
            self._save_results(metrics, model_name)  # save json for single fold

        # return prediction results for further XAI analysis
        prediction_dict = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'test_records': test_records
        }

        return metrics, prediction_dict