_base_ = ['./dexycb_handpose.py']

ablation = dict(mode='static_multi_subgraph_dynamic_adjacency_tokentojoint')
use_ablation_checkpoint = False
ablation_checkpoint = None
