try:
    from pytorch_transformers.modeling_utils import *
except ImportError:
    try:
        from transformers import modeling_utils as _hf_modeling_utils
        from transformers.modeling_utils import *
        from transformers.pytorch_utils import Conv1D, prune_linear_layer
        from transformers.configuration_utils import PretrainedConfig
        for _name in ["PreTrainedModel"]:
            if hasattr(_hf_modeling_utils, _name):
                globals()[_name] = getattr(_hf_modeling_utils, _name)
    except ImportError as exc:
        raise ImportError("Install pytorch_transformers or transformers to use MeshGraphormer modeling utilities") from exc

if "prune_linear_layer" not in globals():
    from transformers.pytorch_utils import prune_linear_layer
if "prune_layer" not in globals():
    prune_layer = prune_linear_layer
if "Conv1D" not in globals():
    from transformers.pytorch_utils import Conv1D
if "PretrainedConfig" not in globals():
    from transformers.configuration_utils import PretrainedConfig

WEIGHTS_NAME = globals().get("WEIGHTS_NAME", "pytorch_model.bin")
CONFIG_NAME = globals().get("CONFIG_NAME", "config.json")
TF_WEIGHTS_NAME = globals().get("TF_WEIGHTS_NAME", "model.ckpt")
