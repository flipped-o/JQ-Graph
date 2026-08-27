try:
    from pytorch_transformers.modeling_bert import *
except ImportError:
    try:
        from transformers.models.bert import modeling_bert as _hf_modeling_bert
        from transformers.models.bert.modeling_bert import *
        from transformers.models.bert.configuration_bert import BertConfig
        for _name in [
            "BertModel",
            "BertPreTrainedModel",
            "BertEmbeddings",
            "BertPooler",
            "BertIntermediate",
            "BertOutput",
            "BertSelfOutput",
        ]:
            if hasattr(_hf_modeling_bert, _name):
                globals()[_name] = getattr(_hf_modeling_bert, _name)
    except ImportError as exc:
        raise ImportError("Install pytorch_transformers or transformers to use MeshGraphormer Bert modules") from exc

if "BertConfig" not in globals():
    from transformers.models.bert.configuration_bert import BertConfig

if "load_tf_weights_in_bert" not in globals():
    def load_tf_weights_in_bert(*args, **kwargs):
        raise NotImplementedError("TensorFlow BERT weight conversion is not available in this environment")

BERT_PRETRAINED_MODEL_ARCHIVE_MAP = globals().get("BERT_PRETRAINED_MODEL_ARCHIVE_MAP", {})
BERT_PRETRAINED_CONFIG_ARCHIVE_MAP = globals().get("BERT_PRETRAINED_CONFIG_ARCHIVE_MAP", {})
