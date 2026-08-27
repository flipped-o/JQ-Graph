from pathlib import Path


# 这里把 5 个对比模型统一放到主工程的 modules 目录下，权重统一从 /hy-tmp/weight 读取。
PROJECT_ROOT = Path(__file__).resolve().parents[4]
MODULE_ROOT = PROJECT_ROOT / "modules"
WEIGHT_ROOT = Path("/hy-tmp/weight")


COMPARISON_PROFILES = {
    "hamer": {
        "display_name": "HaMeR",
        "repo_root": MODULE_ROOT / "hamer",
        "checkpoint_name": "hamer.pth",
        "builder": "hamer",
        "input_size": 256,
        "needs_box": True,
    },
    "handmesh": {
        "display_name": "HandMesh / CMR",
        "repo_root": MODULE_ROOT / "handmesh",
        "checkpoint_name": "handmesh.pth",
        "builder": "cmr",
        "input_size": 224,
        "needs_box": False,
    },
    "MeshGraphormer": {
        "display_name": "MeshGraphormer",
        "repo_root": MODULE_ROOT / "MeshGraphormer",
        "checkpoint_name": "MeshGraphormer.pth",
        "builder": "meshgraphormer",
        "input_size": 224,
        "needs_box": False,
    },
    "NVF": {
        "display_name": "NVF",
        "repo_root": MODULE_ROOT / "NVF",
        "checkpoint_name": "NVF.pth",
        "builder": "nvf",
        "input_size": 256,
        "needs_box": False,
    },
    "WiLoR": {
        "display_name": "WiLoR",
        "repo_root": MODULE_ROOT / "WiLoR",
        "checkpoint_name": "wilor.pth",
        "builder": "wilor",
        "input_size": 256,
        "needs_box": False,
    },
}


def get_comparison_profile(name):
    if name not in COMPARISON_PROFILES:
        raise KeyError(f"Unknown comparison model: {name}")

    profile = dict(COMPARISON_PROFILES[name])
    profile["name"] = name
    profile["repo_root"] = Path(profile["repo_root"])
    profile["weight_root"] = Path(profile.get("weight_root", WEIGHT_ROOT))
    profile["checkpoint_path"] = profile["weight_root"] / profile["checkpoint_name"]

    if name == "hamer":
        profile["hamer_model_config"] = (
            profile["repo_root"]
            / "hamer"
            / "configs_compare"
            / "hamer_vit_transformer_model.yaml"
        )

    return profile