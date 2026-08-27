from pathlib import Path
from copy import deepcopy


PROJECT_ROOT = Path(__file__).resolve().parents[4]
# WEIGHT_ROOT = PROJECT_ROOT / 'weight'
WEIGHT_ROOT = Path("/hy-tmp/weight")
METRIC_DEPTH_CHECKPOINT = WEIGHT_ROOT / 'metric_depth_vit_small_800k.pth'
JQGRAPH_TRANSFER_CHECKPOINT = WEIGHT_ROOT / 'JQ_Graph.pth'
DEFAULT_ABLATION_MODE = 'jq_graph'


ABLATION_PROFILES = {
    'jq_graph': {
        'display_name': 'JQ_Graph',
        'checkpoint_name': 'JQ_Graph.pth',
        'token_mode': 'attention',
        'graph_mode': 'graph',
        'mix_mode': 'context',
        'use_dynamic_adjacency': True,
        'gcn_layers': 1,
    },
    'dynamic_adjacency': {
        'display_name': 'ablation_DynamicAdjacency',
        'checkpoint_name': 'ablation_DynamicAdjacency.pth',
        'token_mode': 'attention',
        'graph_mode': 'graph',
        'mix_mode': 'gcn',
        'use_dynamic_adjacency': False,
        'gcn_layers': 1,
    },
    'static_multi_subgraph': {
        'display_name': 'ablation_Static multi subgraph',
        'checkpoint_name': 'ablation_Staticmultisubgraph.pth',
        'token_mode': 'attention',
        'graph_mode': 'manual',
        'mix_mode': 'gcn',
        'use_dynamic_adjacency': True,
        'gcn_layers': 1,
    },
    'static_multi_subgraph_dynamic_adjacency': {
        'display_name': 'ablation_Static multi subgraph_DynamicAdjacency',
        'checkpoint_name': 'ablation_Static multi subgraph_DynamicAdjacency.pth',
        'token_mode': 'attention',
        'graph_mode': 'manual',
        'mix_mode': 'gcn',
        'use_dynamic_adjacency': False,
        'gcn_layers': 1,
    },
    'static_multi_subgraph_dynamic_adjacency_tokentojoint': {
        'display_name': 'ablation_Static multi subgraph_DynamicAdjacency_Tokentojoint',
        'checkpoint_name': 'ablation_Static multi subgraph_DynamicAdjacency_Tokentojoint.pth',
        'token_mode': 'pool_mlp',
        'graph_mode': 'manual',
        'mix_mode': 'gcn',
        'use_dynamic_adjacency': False,
        'gcn_layers': 1,
    },
    'tokentojoint': {
        'display_name': 'ablation_Tokentojoint',
        'checkpoint_name': 'ablation_Tokentojoint.pth',
        'token_mode': 'pool_mlp',
        'graph_mode': 'graph',
        'mix_mode': 'gcn',
        'use_dynamic_adjacency': True,
        'gcn_layers': 1,
    },
}


def resolve_ablation_profile(raw_ablation=None):
    raw_ablation = dict(raw_ablation or {})
    mode = raw_ablation.get('mode', DEFAULT_ABLATION_MODE)
    if mode not in ABLATION_PROFILES:
        raise KeyError(f'未知的消融模式: {mode}')
    profile = deepcopy(ABLATION_PROFILES[mode])
    profile.update({k: v for k, v in raw_ablation.items() if k != 'mode'})
    profile['mode'] = mode
    return profile


def checkpoint_path(profile, project_root=None):
    root = Path(project_root) if project_root else PROJECT_ROOT
    # return root / 'weight' / profile['checkpoint_name']
    return WEIGHT_ROOT / profile['checkpoint_name']


def apply_ablation_profile(cfg, project_root=None):
    raw_ablation = cfg.get('ablation', {})
    profile = resolve_ablation_profile(raw_ablation)
    cfg.ablation = profile
    cfg.ablation_checkpoint = str(checkpoint_path(profile, project_root))
    cfg.checkpoint_name = profile['checkpoint_name']
    cfg.experiment_name = profile['display_name']

    model_cfg = cfg.get('model', {})
    model_cfg.token_mode = profile['token_mode']
    model_cfg.graph_mode = profile['graph_mode']
    model_cfg.mix_mode = profile['mix_mode']
    model_cfg.use_dynamic_adjacency = profile['use_dynamic_adjacency']
    model_cfg.gcn_layers = profile['gcn_layers']
    cfg.model = model_cfg

    # local_backbone = (Path(project_root) if project_root else PROJECT_ROOT) / 'weight' / 'metric_depth_vit_small_800k.pth'
    local_backbone = METRIC_DEPTH_CHECKPOINT
    load_from = cfg.get('load_from', None)
    if load_from and not Path(str(load_from)).is_file() and local_backbone.is_file():
        cfg.load_from = str(local_backbone)
    return profile
