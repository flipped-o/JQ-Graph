import numpy as np

# 示例读取路径，改成当前重新划分后的 DexYCB 数据目录。
npz_path = r"F:\dataset\dataset\dexycb\20200709-subject-01\20200709_141754\836212060125\labels_000009.npz"

data = np.load(npz_path, allow_pickle=True)

print("Keys:")
print(data.files)

for key in data.files:
    value = data[key]
    print("\n" + "=" * 50)
    print("key:", key)
    print("type:", type(value))
    print("shape:", value.shape)
    print("dtype:", value.dtype)
    print("value preview:")
    print(value[:5] if value.ndim > 0 else value)
