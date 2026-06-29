import argparse
import re

from configs.habnet_config import create_habnet_config
# from configs.fusion_config import create_datacube_multimodal_config
from scripts import MultiFoldDataSplitter  # DataSplitter
from src.evaluators.nested_cv_evaluator import NestedCVModelEvaluator
from src.evaluators.multifold_evaluator import MultiFoldModelEvaluator
# from src.models.pretrained_cnn_lstm_single import CNNLSTMTrainer
from src.models.habnet import HABNetTrainer
# from src.models.EnhancedMultiModalTrainer import EnhancedMultiModalTrainer
# from src.models.fusion_model import DatacubeMultiModalTrainer


def _backbone_to_run_name(backbone: str) -> str:
    """Sanitize backbone name for wandb/display (e.g. vit_small_patch16_224.dino -> vit_small_patch16_224_dino)."""
    return re.sub(r"[./\\]", "_", backbone).strip("_")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train HABNet with different backbones (CNN, ViT, ConvNeXt, DINO)')
    parser.add_argument('--time_steps', type=str, default=None,
                        help='Number of time steps to use (negative for last N steps)')
    parser.add_argument('--backbone', type=str, default=None,
                        help='timm backbone name (e.g. resnet50, vit_base_patch16_224, convnext_tiny, vit_small_patch16_224.dino). '
                             'If set, runs a single backbone; otherwise uses config default.')
    parser.add_argument('--wandb_project', type=str, default=None,
                        help='Override wandb project (e.g. HABShield_Benchmark). Uses config if not set.')
    parser.add_argument('--eval_only', action='store_true', help='Skip training, only evaluate existing checkpoints')
    parser.add_argument('--linear_probe', action='store_true',
                        help='Freeze backbone and train classifier only (LSTM + MLP). Use with --backbone e.g. vit_base_patch14_dinov2.')
    parser.add_argument('--linear_probe_10ch', action='store_true',
                        help='Freeze backbone except patch_embed; train patch_embed + LSTM + MLP (for 10-channel input with DINOv2).')
    parser.add_argument('--linear_probe_10to3', action='store_true',
                        help='Learnable 1x1 conv 10ch->3ch, backbone (patch_embed included) frozen. Preserves pretrained weights fully.')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size (e.g. 8 for DINOv2-Large full fine-tune on 40GB GPU to avoid OOM).')
    parser.add_argument('--learning_rate', type=float, default=None,
                        help='Override learning rate (e.g. 5e-4 for smaller backbones or linear probes).')
    # Default is None (not 'correct') so we can distinguish "user did not pass
    # --wavelength_mode" (run_name unchanged, original main-table checkpoints
    # reachable) from "user explicitly requested correct mode for the ablation"
    # (run_name tagged with _wl_correct).  When None, downstream code treats
    # the mode as 'correct'.
    parser.add_argument('--wavelength_mode', type=str, default=None,
                        choices=['correct', 'shuffled', 'constant', 'random'],
                        help='Panopticon wavelength-ablation mode. Only meaningful with --backbone panopticon. '
                             'If omitted, runs in correct mode without retagging the run name.')
    args = parser.parse_args()
    _wavelength_mode_explicit = args.wavelength_mode is not None
    if not _wavelength_mode_explicit:
        args.wavelength_mode = 'correct'

    EVALUATION_ONLY = args.eval_only

    config = create_habnet_config()

    if args.time_steps is not None:
        config['label']['label_col'] = args.time_steps

    if args.wandb_project is not None:
        config.setdefault('wandb', {})['project'] = args.wandb_project

    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
        config['hyperparameter_tuning']['search_space']['HABNet']['batch_size'] = [args.batch_size]
        if 'CNNLSTM' in config['hyperparameter_tuning']['search_space']:
            config['hyperparameter_tuning']['search_space']['CNNLSTM']['batch_size'] = [args.batch_size]

    if args.learning_rate is not None:
        config['training']['learning_rate'] = args.learning_rate

    # Single backbone run (benchmark) or default config
    if args.backbone is not None:
        config['models']['HABNet']['backbone'] = args.backbone
        run_name = f"HABNet_{_backbone_to_run_name(args.backbone)}_TemporalCV"
        if args.linear_probe_10ch:
            config['models']['HABNet']['freeze_backbone_except_patch_embed'] = True
            run_name = f"HABNet_{_backbone_to_run_name(args.backbone)}_LinearProbe10ch_TemporalCV"
        elif args.linear_probe_10to3:
            config['models']['HABNet']['use_10to3_projection'] = True
            run_name = f"HABNet_{_backbone_to_run_name(args.backbone)}_LinearProbe10to3_TemporalCV"
        elif args.linear_probe:
            config['models']['HABNet']['freeze_backbone'] = True
            run_name = f"HABNet_{_backbone_to_run_name(args.backbone)}_LinearProbe_TemporalCV"
        # Panopticon wavelength ablation: tag run/checkpoint dirs with the mode
        # whenever --wavelength_mode is explicitly set on the command line.  We
        # do not mutate the run_name when the flag is left at its default, so
        # the existing main-table Panopticon LP checkpoints (run name without
        # the _wl_* suffix) remain reachable.
        if args.backbone == 'panopticon' and _wavelength_mode_explicit:
            config['models']['HABNet']['wavelength_mode'] = args.wavelength_mode
            run_name = f"{run_name}_wl_{args.wavelength_mode}"
        models_to_train = {run_name: HABNetTrainer}
    else:
        models_to_train = {
            'HABNet_vit_pwee_TemporalCV': HABNetTrainer,
        }

    if config['split']['use_multi_fold']:
        splitter = MultiFoldDataSplitter(config)
    elif config['split']['use_nested_cv']:
        splitter = MultiFoldDataSplitter(config)
    else:
        splitter = DataSplitter(config)

    if config['split']['use_multi_fold']:
        print("🔄 Using multifold dataset split")

        # Loading existing splits or creating new ones
        fold_splits = splitter.load_multi_fold_splits(
            fold_info_path=config['paths']['splits_dir'] + '/multi_fold_info.json')

        enable_xai = config.get('xai', {}).get('enabled', False)
        evaluator = MultiFoldModelEvaluator(config)
        all_results = evaluator.evaluate_models_multifold(fold_splits, models_to_train, False, load_existing=EVALUATION_ONLY)

    elif config['split']['use_nested_cv']:
        print("🔄 Using nested cross-validation dataset split")
        fold_splits = splitter.load_nested_cv_splits(
            fold_info_path=config['paths']['splits_dir'] + '/nested_cv_info.json')
        evaluator = NestedCVModelEvaluator(config)
        all_results = evaluator.evaluate_models_nested_cv(fold_splits, models_to_train, False,
                                                          load_existing=EVALUATION_ONLY)