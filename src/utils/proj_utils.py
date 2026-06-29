"""
Utility functions: logging, checkpointing, visualization, TensorBoard
"""
import os
import logging
import socket
import time

import torch
import yaml
from matplotlib import pyplot as plt
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import (
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def setup_logger(name: str, log_file: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create a logger that writes to both a file and the console.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(level)
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    # Formatter
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    # Add handlers if not already added
    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


def ensure_dir(path): # todo keep or remove?
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def save_checkpoint(state: dict, filepath: str) -> None:
    """
    Save training state to disk, including model and optimizer.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)


def load_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    filepath: str) -> int:
    """
    Load model and optimizer state from checkpoint. Returns last epoch.
    """
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optim_state'])
    return checkpoint.get('epoch', 0)


def init_tensorboard(log_dir: str, cfg: dict = None, comment: str = '') -> SummaryWriter:
    """
    Initialize a TensorBoard writer.
    If cfg is provided, logs it as text and records hparams.
    """
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir, comment=comment)

    if cfg is not None:
        writer.add_text('config', yaml.safe_dump(cfg))
    return writer


def log_gradients(model: torch.nn.Module,
                  writer: SummaryWriter,
                  epoch: int) -> None:
    """
    For every parameter in the model, log its gradient histogram.
    """
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            writer.add_histogram(f'grads/{name}', param.grad.cpu().data.numpy(), epoch)
            writer.add_histogram(f'params/{name}', param.cpu().data.numpy(), epoch)


def plot_loss_curve(train_losses: list,
                    val_losses: list,
                    save_path: str = None) -> None:
    """
    Plot training and validation loss over epochs.
    """
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.show()
    if save_path:
        plt.savefig(save_path)
    plt.close()


def plot_roc_curve(labels: list,
                   scores: list,
                   save_path: str = None) -> float:
    """
    Compute and plot ROC curve; return AUC.
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    if save_path:
        plt.savefig(save_path)
    plt.show() # ensure after save_path, otherwise it will empty the figure to save
    plt.close()
    return roc_auc


def compute_metrics(y_true, y_pred, y_score=None, average='binary'):
    """
    Compute and return dict of accuracy, precision, recall, f1, (roc_auc).

    Args:
        y_true (array-like)
        y_pred (array-like)
        y_score (array-like, optional): for ROC AUC
        average (str): 'binary', 'micro', 'macro' or 'weighted'，for sklearn func
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1': f1_score(y_true, y_pred, average=average, zero_division=0),
    }
    if y_score is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_score)
        except ValueError:
            metrics['roc_auc'] = None
    return metrics


def plot_confusion_matrix(y_true, y_pred, classes=None, normalize=False, figsize=(6, 6), cmap=plt.cm.Blues):
    """
    Args:
        y_true, y_pred: array-like
        classes (list of str)
        normalize (bool)
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    ticks = np.arange(cm.shape[0])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    if classes is not None:
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.set_yticklabels(classes)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    return fig


def classification_report_str(y_true, y_pred, target_names=None):
    """
    return sklearn classification_report
    """
    return classification_report(y_true, y_pred, target_names=target_names, zero_division=0)

def log_env_info(logger: logging.Logger) -> None:
    """
    Logs environment info: hostname, time, torch/cuda versions, GPU name.
    """
    logger.info(f"Host: {socket.gethostname()}")
    logger.info(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    logger.info(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        logger.info(f"CUDA: {torch.version.cuda}, GPU: {torch.cuda.get_device_name(0)}")
    else:
        logger.info("CUDA not available, running on CPU")

if __name__ == '__main__':
    # test plot
    y_true = [0, 1, 0, 1, 1]
    y_pred = [0, 0, 0, 1, 1]
    plot_confusion_matrix(y_true, y_pred, classes=['0', '1'])
    plot_roc_curve(y_true, y_pred) # multiclass format is not supported
    plot_loss_curve([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])

