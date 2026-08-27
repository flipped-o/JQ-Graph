_base_ = ['./dexycb_handpose.py']

ablation = dict(mode='dynamic_adjacency')
use_ablation_checkpoint = False
ablation_checkpoint = None
