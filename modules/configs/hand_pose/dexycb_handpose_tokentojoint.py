_base_ = ['./dexycb_handpose.py']

ablation = dict(mode='tokentojoint')
use_ablation_checkpoint = False
ablation_checkpoint = None
