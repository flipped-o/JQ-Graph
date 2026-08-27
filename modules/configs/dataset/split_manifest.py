import json
from pathlib import Path


def build_sequence_key(*parts):
    return "|".join(str(part).replace("\\", "/") for part in parts)


def load_split_manifest(split_file):
    split_file = Path(split_file)
    if not split_file.is_file():
        return None
    with split_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_split_manifest(split_file, manifest):
    split_file = Path(split_file)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with split_file.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

