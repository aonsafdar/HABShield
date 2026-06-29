import os
import json
import sys
import time
from datetime import datetime
from typing import Dict, Tuple, Optional

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from src.datasets.hab_dataset import HABDataset

class SocketFilter:
    def __init__(self, original_stderr):
        self.original_stderr = original_stderr

    def write(self, message):
        lines = message.split('\n')
        filtered_lines = [
            line for line in lines
            if not ('Connected to:' in line or 'socket.socket' in line)
        ]
        if filtered_lines:
            self.original_stderr.write('\n'.join(filtered_lines))

    def flush(self):
        self.original_stderr.flush()

sys.stderr = SocketFilter(sys.stderr)

from torch.utils.tensorboard import SummaryWriter

import timm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.models.Trainer import BaseTrainer


def _remap_norm_to_fc_norm(state_dict: dict, model: nn.Module) -> dict:
    """Remap checkpoint keys 'norm.*' -> 'fc_norm.*' for DINOv2 / ViT checkpoints that use 'norm'."""
    return {
        ('fc_norm.' + k.split('.', 1)[1] if k in ('norm.weight', 'norm.bias') else k): v
        for k, v in state_dict.items()
    }


def _adapt_dinov2_checkpoint(state_dict: dict, model: nn.Module) -> dict:
    """Remap norm->fc_norm and interpolate pos_embed when resolution differs (e.g. DINOv2 518px -> 100px)."""
    out = _remap_norm_to_fc_norm(state_dict, model)
    if 'pos_embed' not in out:
        return out
    ckpt_pos = out['pos_embed']
    if not hasattr(model, 'pos_embed'):
        return out
    target_pos = model.pos_embed
    if ckpt_pos.shape == target_pos.shape:
        return out
    import math
    from timm.layers import resample_abs_pos_embed
    num_prefix = 1
    target_num = target_pos.shape[1] - num_prefix  # e.g. 50 - 1 = 49
    new_hw = int(math.sqrt(target_num))
    if new_hw * new_hw != target_num:
        return out  # non-square, skip interpolation
    new_size = [new_hw, new_hw]
    out['pos_embed'] = resample_abs_pos_embed(
        ckpt_pos, new_size=new_size, num_prefix_tokens=num_prefix
    )
    return out


def _create_granite_ocean_backbone(in_channels: int, img_size: Tuple[int, int]) -> nn.Module:
    """Create Granite-Geospatial-Ocean backbone (Prithvi-EO ViT pretrained on Sentinel-3 ocean colour)."""
    from src.models.granite_ocean_backbone import GraniteOceanBackbone
    return GraniteOceanBackbone(in_channels=in_channels, img_size=img_size)


def _create_panopticon_backbone(
    in_channels: int,
    img_size: Tuple[int, int],
    wavelength_mode: str = 'correct',
) -> nn.Module:
    """Create Panopticon backbone (DINOv2-based ViT-B/14 with wavelength-aware cross-attention)."""
    from src.models.panopticon_backbone import PanopticonBackbone
    return PanopticonBackbone(
        in_channels=in_channels,
        img_size=img_size,
        wavelength_mode=wavelength_mode,
    )


def _create_timm_backbone(
    backbone_name: str,
    in_channels: int,
    img_size: Tuple[int, int],
    wavelength_mode: str = 'correct',
) -> nn.Module:
    """Create timm backbone with pretrained=True; work around norm/fc_norm key mismatch (e.g. DINOv2 .lvd142m)."""
    if backbone_name == 'granite_ocean':
        return _create_granite_ocean_backbone(in_channels, img_size)
    if backbone_name == 'panopticon':
        return _create_panopticon_backbone(in_channels, img_size, wavelength_mode=wavelength_mode)

    kwargs = dict(
        pretrained=True,
        in_chans=in_channels,
        num_classes=0,
        global_pool='avg',
    )
    try:
        return timm.create_model(backbone_name, **kwargs, img_size=img_size)
    except TypeError as e:
        if 'img_size' not in str(e):
            raise
        return timm.create_model(backbone_name, **kwargs)
    except RuntimeError as e:
        err_msg = str(e)
        if ('fc_norm' in err_msg and 'norm' in err_msg) or ('state_dict' in err_msg and 'norm' in err_msg):
            # Checkpoint uses 'norm', model expects 'fc_norm' (e.g. vit_large_patch14_dinov2.lvd142m)
            try:
                backbone = timm.create_model(
                    backbone_name,
                    pretrained=False,
                    in_chans=in_channels,
                    num_classes=0,
                    global_pool='avg',
                    img_size=img_size,
                )
            except TypeError:
                backbone = timm.create_model(
                    backbone_name,
                    pretrained=False,
                    in_chans=in_channels,
                    num_classes=0,
                    global_pool='avg',
                )
            if getattr(backbone, 'default_cfg', None):
                from timm.models._builder import load_pretrained
                load_pretrained(
                    backbone,
                    pretrained_cfg=backbone.default_cfg,
                    num_classes=0,
                    in_chans=in_channels,
                    filter_fn=_adapt_dinov2_checkpoint,
                    strict=True,
                )
            return backbone
        raise


class habnet(nn.Module):
    """
    HABNet: ViT backbone + LSTM + classifier for HAB binary classification.

    1) Loads a timm ViT pretrained on ImageNet, with in_chans=M (e.g. 10) and num_classes=0.
    2) Global average pooling gives one feature vector per frame (no classification head).
    3) Per-frame features are fed through an LSTM; last time step is used.
    4) A small MLP head maps LSTM output to num_classes (2).

    We finetune the whole model (backbone + LSTM + head); the backbone is not frozen.
    If freeze_backbone=True (linear probe), only the LSTM + classifier are trained.
    If use_10to3_projection=True: learnable 1x1 conv 10ch->3ch, backbone (in_chans=3) frozen.
    """

    def __init__(
        self,
        in_channels: int,           # M, e.g. 10 bands
        backbone_name: str = 'vit_pwee_patch16_reg1_gap_256.sbb_in1k',
        # https://huggingface.co/timm/nasnetalarge.tf_in1k
        # https://huggingface.co/timm/vit_pwee_patch16_reg1_gap_256.sbb_in1k
        # timm/vit_mediumd_patch16_reg4_gap_256.sbb_in12k_ft_in1k
        # https://huggingface.co/timm/vit_little_patch16_reg1_gap_256.sbb_in12k_ft_in1k
        # DINOv2 (timm): vit_small_patch14_dinov2, vit_base_patch14_dinov2, vit_large_patch14_dinov2
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.2,
        num_classes: int = 2,
        img_size: Tuple[int, int] = (100, 100),
        freeze_backbone: bool = False,
        freeze_backbone_except_patch_embed: bool = False,
        use_10to3_projection: bool = False,
        wavelength_mode: str = 'correct',
    ):
        super().__init__()

        self.in_channels = in_channels
        self.backbone_name = backbone_name
        self.freeze_backbone = freeze_backbone
        self.freeze_backbone_except_patch_embed = freeze_backbone_except_patch_embed
        self.use_10to3_projection = use_10to3_projection
        self.wavelength_mode = wavelength_mode
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.bidirectional = bidirectional
        self.dropout = dropout
        self.num_classes = num_classes
        self.img_size = img_size

        # ViT-style models accept img_size; ResNet/ConvNeXt etc. do not
        backbone_in_chans = 3 if use_10to3_projection else in_channels
        self.backbone = _create_timm_backbone(
            backbone_name,
            in_channels=backbone_in_chans,
            img_size=img_size,
            wavelength_mode=wavelength_mode,
        )

        if use_10to3_projection:
            self.conv_10to3 = nn.Conv2d(in_channels, 3, kernel_size=1, bias=True)
            for p in self.backbone.parameters():
                p.requires_grad = False
            n_conv = sum(p.numel() for p in self.conv_10to3.parameters())
            n_backbone = sum(p.numel() for p in self.backbone.parameters())
            print(f"Linear probe (10→3): 1x1 conv ({n_conv:,} params) + frozen backbone ({n_backbone:,} params)")

        # dim of feature vector per frame:
        # print(self.backbone.feature_info)
        # feat_dim = self.backbone.feature_info[-1]['num_chs']
        feat_dim = self.backbone.num_features # if global_pool='avg': 256
        print(f"Backbone {backbone_name} feature dim: {feat_dim}")

        # ---- 2) LSTM timeseries ----
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0
        )

        lstm_out_dim = lstm_hidden * (2 if bidirectional else 1)

        # ---- 3) MLP head ----
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, lstm_out_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim // 2, num_classes)
        )

        if freeze_backbone_except_patch_embed:
            # Freeze entire backbone except patch_embed (first layer) so it can adapt to in_chans != 3 (e.g. 10-channel).
            n_frozen, n_unfrozen = 0, 0
            for name, p in self.backbone.named_parameters():
                if 'patch_embed' in name:
                    p.requires_grad = True
                    n_unfrozen += p.numel()
                else:
                    p.requires_grad = False
                    n_frozen += p.numel()
            print(f"Linear probe (10ch): patch_embed unfrozen ({n_unfrozen:,} params), rest of backbone frozen ({n_frozen:,} params)")
        elif freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            print(f"Linear probe: backbone frozen ({sum(p.numel() for p in self.backbone.parameters()):,} params)")

    def forward(self, x: torch.Tensor, time_features: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, M, H, W)
           B=batch, T=time steps, M=bands (input channels).
        returns: (B, num_classes) logits
        """
        B, T, M, H, W = x.shape

        # Merge batch & time so we can run through backbone in one go & parallelize:
        x = x.view(B * T, M, H, W)    # → (B*T, M, H, W)
        # print("Input shape:", x.shape)
        if self.use_10to3_projection:
            x = self.conv_10to3(x)   # → (B*T, 3, H, W)
        feats = self.backbone(x)      # → (B*T, C)
        # print("Backbone output shape:", feats.shape) # torch.Size([640, 37, 256])

        # Flatten spatial dimensions while preserving batch dimension
        # This creates translationally variant features as described
        # feats: (B*T, N_tokens, C)
        # B_T, N_tokens, C = feats.shape
        # Flatten tokens into one long feature vector
        # feats = feats.reshape(B_T, N_tokens * C)

        # Restore time dimension:
        feats = feats.view(B, T, -1)  # → (B, T, C) (B, T, 37*256) = (B, T, 9472)
        # print("Before LSTM shape:", feats.shape) # torch.Size([64, 10, 9472])

        # LSTM:
        lstm_out, _ = self.lstm(feats)   # → (B, T, lstm_hidden)
        last_output = lstm_out[:, -1, :]      # pick last time‑step → (B, lstm_hidden)

        # Classifier:
        logits = self.classifier(last_output)  # → (B, num_classes)
        return logits


class HABNetTrainer(BaseTrainer):

    def __init__(self, config: Dict):
        super().__init__(config, 'HABNet')

        self.model = None
        self.device = None
        self.optimizer = None
        self.criterion = None
        self.scheduler = None

        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'learning_rate': [],
            'epoch_time': [],
        }

        # TensorBoard
        self.writer = None
        self._setup_logging = True

    def _setup_model(self):
        model_config = self.config.get('models', {}).get('HABNet', {})

        self.model = habnet(
            in_channels=model_config.get('in_channels', 10),
            backbone_name=model_config.get('backbone', 'vit_pwee_patch16_reg1_gap_256.sbb_in1k'),
            lstm_hidden=model_config.get('lstm_hidden', 128),
            lstm_layers=model_config.get('lstm_layers', 1),
            bidirectional=model_config.get('bidirectional', False),
            dropout=model_config.get('dropout', 0.2),
            num_classes=model_config.get('num_classes', 2),
            img_size=tuple(model_config.get('img_size', [100, 100])),
            freeze_backbone=model_config.get('freeze_backbone', False),
            freeze_backbone_except_patch_embed=model_config.get('freeze_backbone_except_patch_embed', False),
            use_10to3_projection=model_config.get('use_10to3_projection', False),
            wavelength_mode=model_config.get('wavelength_mode', 'correct'),
        )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.backends.cudnn.benchmark = True  # optimize CUDA
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()
        else:
            self.device = torch.device('cpu')
        self.model.to(self.device)

        print(f"Device: {self.device}")
        n_all = sum(p.numel() for p in self.model.parameters())
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"#Parameters: {n_all:,} ({n_train:,} trainable)")

    def _setup_training(self, fold_model_name = ''):
        training_config = self.config.get('training', {})

        self.criterion = nn.CrossEntropyLoss()

        lr = float(training_config.get('learning_rate', 1e-4))
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.Adam(
            trainable,
            lr=lr,
            weight_decay=training_config.get('weight_decay', 1e-5)
        )

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=training_config.get('scheduler_patience', 5),
            factor=training_config.get('scheduler_factor', 0.5)
        )

        # TensorBoard
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        tb_dir = self.output_dir / f"tensorboard_{timestamp}" if fold_model_name == '' else self.output_dir / f"tensorboard_{timestamp}_{fold_model_name}"
        if self._setup_logging:
            tb_dir.mkdir(exist_ok=True)
            self.writer = SummaryWriter(tb_dir)

    def _process_datacube_batch(self, batch: Dict, time_steps: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rebuild HABNet

        Args:
            batch: batch data from DataLoader
            time_steps: define the time step from HABNet

        Returns:
            processed data and labels
        """
        cubes = batch['cube']  # (B, T, M, H, W)
        labels = batch['label']  # (B,) ## CHANGE to different horizon label
        time_features = batch.get('time_features', None)

        # Apply time step selection
        if time_steps is not None:
            if time_steps > 0:
                cubes = cubes[:, :time_steps, :, :, :]  # first n timesteps
                if time_features is not None:
                    time_features = time_features[:, :time_steps, :]
            else:
                cubes = cubes[:, time_steps:, :, :, :]  # last n timesteps
                if time_features is not None:
                    time_features = time_features[:, time_steps:, :]

        return cubes, labels, time_features

    def prepare_features(self, records: pd.DataFrame, for_training: bool = False, fold_index: int = 0, fold_model_name: str = '') -> DataLoader:
        """
        DataLoader for train/test

        Args:
            records: 数据记录
            for_training: determine shuffling or not
            fold_index:

        Returns:
            DataLoader
        """
        datacube_dir = self.config['paths'].get('datacube_dir', 'data/datacubes')
        label_col = self.config['label'].get('label_col', 'label')
        print("================== LABEL COL: ",label_col)
        dataset = HABDataset(records, datacube_dir, label_col=label_col, fold_index=fold_index, fold_model_name = fold_model_name)

        batch_size = min(self.config['training'].get('batch_size', 16), len(dataset))
        # Cap at 32 to avoid "excessive worker creation" warning on SLURM (max suggested = 32)
        num_workers = min(batch_size, os.cpu_count() or 32, 32)
        return DataLoader(
            dataset,
            batch_size=batch_size,  # cfg['train']['batch_size']
            shuffle=for_training,
            num_workers=num_workers
        )

    def check_training_health(
            self,
            train_loss,
            val_loss,
            epoch,
            best_val_f1_so_far
    ):
        issues = []

        # 1) sanity check
        if not np.isfinite(val_loss) or not np.isfinite(train_loss):
            issues.append("Loss is NaN/inf (possible exploding gradients).")

        # 2) low F1
        if epoch > 8 and best_val_f1_so_far < 0.4:
            issues.append("Potential underfitting: F1 remains very low after 8 epochs.")

        if issues:
            print(f"⚠️  Training issues at epoch {epoch + 1}:")
            for msg in issues:
                print("   -", msg)

        return len(issues) == 0

    def fit(self, train_records: pd.DataFrame, val_records: pd.DataFrame = None, fold_index = 99, fold_model_name = ''):
        print("\n=== ⏳ Training CNN-LSTM ===")

        # check multifold
        is_multifold = self.config['split'].get('use_multi_fold', False)

        self._setup_model() # to initialise model
        self._setup_training(fold_model_name) # to initialise training

        print("=== Prepare training data ===")
        train_loader = self.prepare_features(train_records, for_training=True, fold_index = fold_index, fold_model_name = fold_model_name)

        val_loader = None
        if val_records is not None:
            print("=== Prepare validation data ===")
            val_loader = self.prepare_features(val_records, for_training=False, fold_index = fold_index, fold_model_name = fold_model_name)

        # train configuration
        training_config = self.config.get('training', {})
        epochs = training_config.get('epochs', 20 if is_multifold else 50)
        patience = training_config.get('patience', 5 if is_multifold else 10)
        save_interval = training_config.get('save_interval', 10)
        log_interval = training_config.get('log_interval', 20 if is_multifold else 10)

        # early stopping
        ### Stop if: 1) validation F1 shows no meaningful improvement for N epochs, and
        # 2) validation loss is no longer decreasing (increasing or plateau).
        # Immediately stop if loss diverges (NaN/Inf).
        # Health checks only print warnings and do not stop training.
        best_val_f1 = 0.0
        patience_counter = 0
        min_delta = 0.002  # tuning
        val_losses = []
        best_epoch = 0

        # Start training
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            train_metrics = self._train_epoch(train_loader, epoch, log_interval, is_multifold)

            val_metrics = None
            if val_records is not None:
                val_metrics = self._validate_epoch(val_loader, epoch, is_multifold)
                val_losses.append(val_metrics['loss'])

                epoch_time = time.time() - epoch_start
                print(f"Epoch {epoch}/{epochs} finished, time cost: {epoch_time:.1f}s")
                # Save to TensorBoard
                self._log_metrics(epoch, train_metrics, val_metrics, epoch_time)

                # update learning rate
                self.scheduler.step(val_metrics['loss'])

                # Evaluation for Early Stopping
                # ---- 1. NaN / INF ----
                if not np.isfinite(val_metrics['loss']):
                    print("Val loss is NaN/inf, stop.")
                    break

                self.check_training_health(train_metrics['loss'], val_metrics['loss'], epoch, best_val_f1)

                # ---- 2. F1-based early stopping ----
                if val_metrics['f1'] > best_val_f1 + min_delta:
                    best_val_f1 = val_metrics['f1']
                    patience_counter = 0
                    checkpoint_name = 'best' if fold_model_name == '' else f'{fold_model_name}_best'
                    self._save_checkpoint(checkpoint_name, epoch, val_metrics['f1'])
                    best_epoch = epoch
                else:
                    patience_counter += 1

                # ---- 3. patience，check val_loss ----
                if patience_counter >= patience:
                    print(
                        f"fold_{fold_index}： {patience} epochs without improvement")
                    # val_loss from last few epoch
                    window = min(5, len(val_losses))
                    recent_val_losses = val_losses[-window:]
                    val_loss_trend = recent_val_losses[-1] - recent_val_losses[0]

                    # val_loss getting worse（> 0.01
                    if val_loss_trend > 0.01:
                        print(f"fold_{fold_index} Early Stopped at epoch-{epoch}: "
                              f"val loss is increasing.")
                        break

                    # val_loss（|trend| < 0.005），plateau
                    if abs(val_loss_trend) < 0.005:
                        print(f"fold_{fold_index} Early Stopped at epoch-{epoch}: "
                              f"val has plateaued.")
                        break

                    # val_loss decrease slowly, continue, but F1 may be worse
                    patience_counter -= 1 if patience_counter > 0 else 0

            else:
                # only training without validation
                epoch_time = time.time() - epoch_start
                print(f"Epoch {epoch}/{epochs} finished, time cost: {epoch_time:.1f}s")
                self._log_metrics(epoch, train_metrics, val_metrics, epoch_time)

            # save trained model
            if epoch % save_interval == 0:
                f1_score = val_metrics.get('f1', 0) if val_metrics is not None else train_metrics['f1']
                checkpoint_name = f'epoch_{epoch}' if fold_model_name == '' else f'{fold_model_name}_epoch_{epoch}'
                self._save_checkpoint(checkpoint_name, epoch, f1_score)

        total_time = time.time() - start_time

        print(f"\n=== CNN+LSTM training fold_{fold_index} finished. ===")
        print(f"Total time cost: {total_time / 60:.1f} mins")
        print(f"Best validation F1: {best_val_f1:.4f}")

        self._save_training_history(fold_index, fold_model_name)
        # close Tensorboard
        if self.writer:
            self.writer.close()

        self.is_fitted = True

        return best_epoch # best epoch for hyperparameter tuning

    def _train_epoch(self, train_loader: DataLoader, epoch: int, log_interval: int, is_quiet: bool = False) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        time_steps = self.config.get('models', {}).get('HABNet', {}).get('time_steps', None)

        for batch_idx, batch in enumerate(train_loader, 1):
            cubes, labels, time_features = self._process_datacube_batch(batch, time_steps)
            if batch_idx == 0:
                print(f"✅ Datacube X,Y shape: X={cubes.shape}, y={labels.shape}")
            # Move batch to device
            batch_x = cubes.to(self.device)
            batch_y = labels.to(self.device)
            batch_time = time_features.to(self.device) if time_features is not None else None

            # forward
            # add time fusion
            logits = self.model(batch_x, batch_time) if batch_time is not None else self.model(batch_x)
            loss = self.criterion(logits, batch_y)

            # backward
            self.optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # save
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            labels = batch_y.cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)

            # if multifold, skip logging
            # if not is_quiet and batch_idx % log_interval == 0:
            if batch_idx % log_interval == 0:
                print(f"  Epoch[{epoch}] Batch[{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f}")

        # compute epoch metrics
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='binary' if len(set(all_labels)) == 2 else 'macro', zero_division=0)

        # if not is_quiet:
        print(f" Epoch {epoch} Training - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}, F1: {f1:.4f}")

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'f1': f1
        }

    def _validate_epoch(self, val_loader: DataLoader, epoch: int, is_quiet: bool = False) -> Dict[str, float]:
        self.model.eval()

        total_loss = 0.0
        all_preds = []
        all_labels = []

        time_steps = self.config.get('models', {}).get('HABNet', {}).get('time_steps', None)

        with torch.no_grad():
            for batch in val_loader:
                cubes, labels, time_features = self._process_datacube_batch(batch, time_steps)
                # Move batch to device
                batch_x = cubes.to(self.device)
                batch_y = labels.to(self.device)
                batch_time = time_features.to(self.device) if time_features is not None else None

                logits = self.model(batch_x, batch_time) if batch_time is not None else self.model(batch_x)
                loss = self.criterion(logits, batch_y)

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                labels = batch_y.cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(labels)

        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average='binary' if len(set(all_labels)) == 2 else 'macro', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='binary' if len(set(all_labels)) == 2 else 'macro', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='binary' if len(set(all_labels)) == 2 else 'macro', zero_division=0)

        # if not is_quiet:
        print(f" Epoch {epoch} Validation - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}, "
              f"Prec: {precision:.4f}, Rec: {recall:.4f}, F1: {f1:.4f}")

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def _log_metrics(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float] = None, epoch_time = None):

        self.training_history['train_loss'].append(train_metrics['loss'])
        self.training_history['train_acc'].append(train_metrics['accuracy'])
        self.training_history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
        self.training_history['epoch_time'].append(epoch_time)

        if val_metrics:
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['val_acc'].append(val_metrics['accuracy'])
            self.training_history['val_f1'].append(val_metrics['f1'])

        # TensorBoard
        if self.writer:
            self.writer.add_scalar('Loss/Train', train_metrics['loss'], epoch)
            self.writer.add_scalar('Accuracy/Train', train_metrics['accuracy'], epoch)
            self.writer.add_scalar('F1/Train', train_metrics['f1'], epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)

            if val_metrics:
                self.writer.add_scalar('Loss/Val', val_metrics['loss'], epoch)
                self.writer.add_scalar('Accuracy/Val', val_metrics['accuracy'], epoch)
                self.writer.add_scalar('Precision/Val', val_metrics['precision'], epoch)
                self.writer.add_scalar('Recall/Val', val_metrics['recall'], epoch)
                self.writer.add_scalar('F1/Val', val_metrics['f1'], epoch)

        # Weights & Biases
        if WANDB_AVAILABLE and self.config.get('wandb', {}).get('enabled', False) and wandb.run is not None:
            log_dict = {
                'epoch': epoch,
                'train/loss': train_metrics['loss'],
                'train/accuracy': train_metrics['accuracy'],
                'train/f1': train_metrics['f1'],
                'learning_rate': self.optimizer.param_groups[0]['lr'],
            }
            if val_metrics:
                log_dict['val/loss'] = val_metrics['loss']
                log_dict['val/accuracy'] = val_metrics['accuracy']
                log_dict['val/precision'] = val_metrics['precision']
                log_dict['val/recall'] = val_metrics['recall']
                log_dict['val/f1'] = val_metrics['f1']
            if epoch_time is not None:
                log_dict['epoch_time_sec'] = epoch_time
            wandb.log(log_dict, step=epoch)

    def _save_checkpoint(self, name: str, epoch: int, score: float):

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'score': score,
            'config': self.config,
            'training_history': self.training_history,
            'model_params': {
                'in_channels': self.model.in_channels,
                'backbone_name': self.model.backbone_name,
                'lstm_hidden': self.model.lstm_hidden,
                'lstm_layers': self.model.lstm_layers,
                'bidirectional': self.model.bidirectional,
                'dropout': self.model.dropout,
                'num_classes': self.model.num_classes,
                'img_size': self.model.img_size,
                'freeze_backbone': getattr(self.model, 'freeze_backbone', False),
                'freeze_backbone_except_patch_embed': getattr(self.model, 'freeze_backbone_except_patch_embed', False),
                'use_10to3_projection': getattr(self.model, 'use_10to3_projection', False),
            }
        }

        checkpoint_path = self.output_dir / f"checkpoint_{name}.pth"
        torch.save(checkpoint, checkpoint_path)

        if name == 'best' or 'best' in name:
            print(f"  ✅ Save best model: {checkpoint_path} (F1: {score:.4f})")
        else:
            print(f"  💾 Save checkpoint: {checkpoint_path}")

    def _save_training_history(self, fold_index=99, fold_model_name = None):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        model_name = f"habnet_{timestamp}"
        history_path = self.output_dir / f"{model_name}_{fold_model_name}_training_history.json"

        serializable_history = {}
        for key, values in self.training_history.items():
            serializable_history[key] = [float(v) if not isinstance(v, (int, float, str)) else v for v in values]

        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)

        print(f"📊 Training history saved at: {history_path}")

    def save_model(self, suffix: str = ""):
        if not self.is_fitted:
            raise ValueError("Not trained, call fit() first")

        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        model_name = f"habnet_{timestamp}_{suffix}"

        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_params': {
                'in_channels': self.model.in_channels,
                'backbone_name': self.model.backbone_name,
                'lstm_hidden': self.model.lstm_hidden,
                'lstm_layers': self.model.lstm_layers,
                'bidirectional': self.model.bidirectional,
                'dropout': self.model.dropout,
                'num_classes': self.model.num_classes,
                'img_size': self.model.img_size,
                'freeze_backbone': getattr(self.model, 'freeze_backbone', False),
                'freeze_backbone_except_patch_embed': getattr(self.model, 'freeze_backbone_except_patch_embed', False),
                'use_10to3_projection': getattr(self.model, 'use_10to3_projection', False),
            },
            'config': self.config,
            'training_history': self.training_history,
            'timestamp': timestamp,
            'device': str(self.device)
        }

        model_path = self.output_dir / f"{model_name}.pth"
        torch.save(model_data, model_path)

        print(f"🎯 Model saved at: {model_path}")
        return model_path

    def load_model(self, model_path: str):

        print(f"📂 Load model: {model_path}")

        model_data = torch.load(model_path, map_location='cpu')

        # rebuild (handle old checkpoints missing new keys)
        params = model_data['model_params']
        for key in ('freeze_backbone', 'freeze_backbone_except_patch_embed', 'use_10to3_projection'):
            if key not in params:
                params[key] = False
        self.model = habnet(**params)

        self.model.load_state_dict(model_data['model_state_dict'])

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        if 'training_history' in model_data:
            self.training_history = model_data['training_history']

        self.is_fitted = True
        print(f"✅ Model loaded & device used: {self.device}")

    def predict(self, test_records: pd.DataFrame, fold_index = 99, fold_model_name = None) -> Dict[str, np.ndarray]:

        if not self.is_fitted:
            raise ValueError("Not trained, call fit() or load_model() first")

        print("🔮 Predicting using testing data...")
        test_loader = self.prepare_features(test_records, for_training=False, fold_index = fold_index, fold_model_name = fold_model_name)

        self.model.eval()
        all_probs = []
        all_preds = []
        all_labels = []

        time_steps = self.config.get('models', {}).get('HABNet', {}).get('time_steps', None)

        with torch.no_grad():
            for batch in test_loader:
                cubes, labels, time_features = self._process_datacube_batch(batch, time_steps)
                batch_x = cubes.to(self.device)
                batch_time = time_features.to(self.device) if time_features is not None else None
                logits = self.model(batch_x, batch_time) if batch_time is not None else self.model(batch_x)
                probs = F.softmax(logits, dim=1)[:, 1]
                preds = torch.argmax(logits, dim=1)

                all_probs.append(probs.cpu())
                all_preds.append(preds.cpu())
                all_labels.append(labels)

        y_prob = torch.cat(all_probs).numpy()
        y_pred = torch.cat(all_preds).numpy()
        y_true = torch.cat(all_labels).numpy()

        print(f"Prediction results:")
        print(f"  True positive count: {np.sum(y_true)}/{len(y_true)}")
        print(f"  Predicted positive count: {np.sum(y_pred)}/{len(y_pred)}")
        print(f"  Probability range: {y_prob.min():.3f} - {y_prob.max():.3f}")

        return {
            'predictions': y_pred,
            'probabilities': y_prob,
            'true_labels': y_true
        }