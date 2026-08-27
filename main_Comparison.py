import sys

from main import main


# ===================== 对比实验切换区 =====================
# 只需要改下面这一行，就能切换当前要训练/验证的对比模型。
# 可选值：hamer, handmesh, MeshGraphormer, NVF, WiLoR
# 这个入口固定走 comparison 分支，不会运行 JQGraph 主模型。
ACTIVE_COMPARISON_MODEL = 'WiLoR'


if __name__ == '__main__':
    print('\nComparison experiment selected')
    print(f"Comparison model: {ACTIVE_COMPARISON_MODEL}")
    if '--experiment' not in sys.argv:
        sys.argv.extend(['--experiment', 'comparison'])
    if '--comparison-model' not in sys.argv:
        sys.argv.extend(['--comparison-model', ACTIVE_COMPARISON_MODEL])
    main()
