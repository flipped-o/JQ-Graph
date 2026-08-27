_base_ = ['./dexycb_handpose.py']

ablation = dict(mode='static_multi_subgraph')
use_ablation_checkpoint = False
ablation_checkpoint = None
