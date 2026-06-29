from pathlib import Path

def create_habnet_config():
    project_root = Path(__file__).parent.parent
    return {
        'paths': {
            'model_dir': str(project_root / 'output' / 'models'),
            'eval_dir': str(project_root / 'output' / 'evaluation'),
            'splits_dir': str(project_root / 'data' / 'splits' / 'custom_nested_cv_20251130_223623_date'), # label
            # .npy files: if zip extracted, they live in datacubes_habnet_day10_2016_2024/datacubes_habnet_day10_2016_2024/
            'datacube_dir': str(project_root / 'data' / 'datacubes_habnet_day10_2016_2024' / 'datacubes_habnet_day10_2016_2024'),
        },
        # ViT backbone: single name used by HABNet. For variants, run with different config or override backbone.
        # timm ViT variants (ImageNet pretrained): vit_tiny_patch16_224, vit_small_patch16_224,
        #   vit_base_patch16_224, vit_large_patch16_224, vit_pwee_patch16_reg1_gap_256.sbb_in1k, etc.
        'models': {
            'HABNet': {
                'in_channels': 10, # 10-band datacube (pretrained ViT is 3-channel; timm adapts first layer)
                'backbone': 'vit_pwee_patch16_reg1_gap_256.sbb_in1k',
                'lstm_hidden': 128,
                'lstm_layers': 1,
                'bidirectional': False,
                'dropout': 0.5,
                'num_classes': 2,
                'img_size': [100, 100],
                'freeze_backbone': False,  # True = linear probe (train classifier only)
                'freeze_backbone_except_patch_embed': False,  # True = freeze backbone except patch_embed (for 10ch input)
                'use_10to3_projection': False,  # True = 1x1 conv 10ch->3ch, backbone frozen (pretrained 3ch)
                # 'time_steps': 8  # optional: use first N or last N time steps
            },
        },
        'training': {
            'epochs': 30,
            'batch_size': 32,
            'learning_rate': 1e-5,
            'weight_decay': 1e-5,
            'patience': 5, # for early stopping, f1 improve
            'save_interval': 10, # for checkpoint saving
            'log_interval': 30,
            'scheduler_patience': 5,
            'scheduler_factor': 0.5,
            'use_amp': True
        },
        'split': {
            'use_multi_fold': False,
            'use_nested_cv': True
        },
        'label': {
            'label_col': 'label'
        },
        'hyperparameter_tuning': {
            'search_space': {
                'HABNet': {
                    'dropout': [0.3],
                    'learning_rate': [1e-5],
                    'batch_size': [64]
                },
                'CNNLSTM': {
                    'dropout': [0.3],
                    'learning_rate': [1e-5],
                    'batch_size': [64]
                }
            },
            'search_method': 'grid_search',
            'n_trials': 10
        },
        # Weights & Biases: set WANDB_PROJECT / WANDB_ENTITY in env or here
        'wandb': {
            'project': 'HABShield',
            'entity': None,  # your wandb username/team
            'enabled': True,
        }
    }