try:
    from pytorch_transformers.file_utils import *
except ImportError:
    try:
        from transformers.utils import cached_file as _cached_file
        PYTORCH_PRETRAINED_BERT_CACHE = None

        def cached_path(url_or_filename, *args, **kwargs):
            return _cached_file(url_or_filename, *args, **kwargs)
    except ImportError as exc:
        raise ImportError("Install pytorch_transformers or transformers to use MeshGraphormer file utilities") from exc
