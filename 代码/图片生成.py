import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def draw_cbam_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(18, 12))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12)
    ax.axis('off')
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # 黑白灰色系
    colors = {
        'box_bg': '#F5F5F5',
        'box_border': '#000000',
        'text_dark': '#000000',
        'text_gray': '#444444',
        'arrow': '#333333',
        'highlight': '#DDDDDD'
    }

    # ==================== 标题区 ====================
    ax.text(9, 11.2, 'CBAM (Convolutional Block Attention Module) 结构图',
            ha='center', va='center', fontsize=18, fontweight='bold', color='black')
    ax.text(9, 10.7, '通道压缩比 r=16  |  执行顺序：通道注意力 → 空间注意力',
            ha='center', va='center', fontsize=13, color='#333333')

    # ==================== 主流程 ====================

    # 1. 输入特征图
    input_box = FancyBboxPatch((1, 5.5), 1.8, 1.6, boxstyle="round,pad=0.05",
                               facecolor='white', edgecolor='black', linewidth=2.5)
    ax.add_patch(input_box)
    ax.text(1.9, 6.3, '输入特征图\nF ∈ R^C', ha='center', va='center',
            fontsize=13, fontweight='bold', color='black')
    ax.text(1.9, 5.7, '(C×H×W)', ha='center', va='center',
            fontsize=11, color='#444444')

    # 箭头 输入 -> 通道注意力
    ax.annotate('', xy=(3.3, 6.3), xytext=(2.8, 6.3),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='black'))

    # 2. 通道注意力模块框
    channel_box = FancyBboxPatch((3.3, 4.8), 3.5, 3.0, boxstyle="round,pad=0.05",
                                 facecolor='#F0F0F0', edgecolor='black', linewidth=2.5)
    ax.add_patch(channel_box)
    ax.text(5.05, 7.6, '通道注意力模块', ha='center', va='center',
            fontsize=14, fontweight='bold', color='black')
    ax.text(5.05, 7.2, 'M_C(F)', ha='center', va='center',
            fontsize=12, color='#444444')

    # 通道注意力内部组件
    # 平均池化
    avg_pool = FancyBboxPatch((3.6, 5.1), 1.2, 0.8, boxstyle="round,pad=0.02",
                              facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(avg_pool)
    ax.text(4.2, 5.5, '平均池化', ha='center', va='center', fontsize=11, fontweight='bold')

    # 最大池化
    max_pool = FancyBboxPatch((5.3, 5.1), 1.2, 0.8, boxstyle="round,pad=0.02",
                              facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(max_pool)
    ax.text(5.9, 5.5, '最大池化', ha='center', va='center', fontsize=11, fontweight='bold')

    # 向下箭头
    ax.annotate('', xy=(4.2, 4.4), xytext=(4.2, 4.9),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))
    ax.annotate('', xy=(5.9, 4.4), xytext=(5.9, 4.9),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # MLP
    mlp_box = FancyBboxPatch((4.2, 3.7), 1.7, 0.8, boxstyle="round,pad=0.02",
                             facecolor='#E8E8E8', edgecolor='black', linewidth=1.8)
    ax.add_patch(mlp_box)
    ax.text(5.05, 4.1, 'MLP (共享)', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(5.05, 3.85, '压缩比 r=16', ha='center', va='center', fontsize=9, color='#555555')

    # MLP后箭头到求和
    ax.annotate('', xy=(5.05, 3.2), xytext=(5.05, 3.5),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # 逐元素求和
    sum_circle = patches.Circle((5.05, 2.9), 0.4, facecolor='white', edgecolor='black', linewidth=2)
    ax.add_patch(sum_circle)
    ax.text(5.05, 2.9, '+', ha='center', va='center', fontsize=16, fontweight='bold')

    # Sigmoid
    sig_c = FancyBboxPatch((4.4, 2.2), 1.3, 0.6, boxstyle="round,pad=0.02",
                           facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(sig_c)
    ax.text(5.05, 2.5, 'Sigmoid', ha='center', va='center', fontsize=11, fontweight='bold')

    # 通道注意力输出箭头
    ax.annotate('', xy=(5.05, 1.8), xytext=(5.05, 2.0),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # 3. 逐元素乘法1
    mult1_box = patches.Rectangle((7.2, 5.7), 1.3, 1.2, facecolor='white', edgecolor='black', linewidth=2.5)
    ax.add_patch(mult1_box)
    ax.text(7.85, 6.3, '逐元素', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(7.85, 5.9, '乘法', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(7.85, 5.5, '×', ha='center', va='center', fontsize=14, fontweight='bold')

    # 箭头 通道注意力 -> 乘法
    ax.annotate('', xy=(7.2, 6.3), xytext=(6.8, 6.3),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='black'))

    # 箭头 输入 -> 乘法（跳跃连接）
    ax.annotate('', xy=(7.2, 5.5), xytext=(2.8, 5.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='black', linestyle='dashed'))
    ax.text(5.0, 5.2, '跳跃连接', ha='center', va='center', fontsize=10, color='#333333')

    # 4. 中间特征图
    mid_box = FancyBboxPatch((9.0, 5.5), 1.8, 1.6, boxstyle="round,pad=0.05",
                             facecolor='white', edgecolor='black', linewidth=2.5)
    ax.add_patch(mid_box)
    ax.text(9.9, 6.3, "F' =", ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(9.9, 5.9, "M_C(F) × F", ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(9.9, 5.5, '(C×H×W)', ha='center', va='center', fontsize=10, color='#444444')

    # 箭头 乘法 -> 中间特征图
    ax.annotate('', xy=(9.0, 6.3), xytext=(8.5, 6.3),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='black'))

    # 5. 空间注意力模块框
    spatial_box = FancyBboxPatch((11.3, 4.8), 3.5, 3.0, boxstyle="round,pad=0.05",
                                 facecolor='#F0F0F0', edgecolor='black', linewidth=2.5)
    ax.add_patch(spatial_box)
    ax.text(13.05, 7.6, '空间注意力模块', ha='center', va='center',
            fontsize=14, fontweight='bold', color='black')
    ax.text(13.05, 7.2, "M_S(F')", ha='center', va='center',
            fontsize=12, color='#444444')

    # 空间注意力内部组件
    avg_pool_s = FancyBboxPatch((11.6, 5.1), 1.3, 0.8, boxstyle="round,pad=0.02",
                                facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(avg_pool_s)
    ax.text(12.25, 5.5, '通道平均池化', ha='center', va='center', fontsize=10, fontweight='bold')

    max_pool_s = FancyBboxPatch((13.2, 5.1), 1.3, 0.8, boxstyle="round,pad=0.02",
                                facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(max_pool_s)
    ax.text(13.85, 5.5, '通道最大池化', ha='center', va='center', fontsize=10, fontweight='bold')

    # 向下箭头
    ax.annotate('', xy=(12.25, 4.4), xytext=(12.25, 4.9),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))
    ax.annotate('', xy=(13.85, 4.4), xytext=(13.85, 4.9),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # 拼接
    concat_box = FancyBboxPatch((12.25, 3.7), 1.6, 0.7, boxstyle="round,pad=0.02",
                                facecolor='#E8E8E8', edgecolor='black', linewidth=1.8)
    ax.add_patch(concat_box)
    ax.text(13.05, 4.05, '通道拼接', ha='center', va='center', fontsize=11, fontweight='bold')

    # 向下箭头
    ax.annotate('', xy=(13.05, 3.2), xytext=(13.05, 3.5),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # 7x7卷积
    conv_box = FancyBboxPatch((12.25, 2.2), 1.6, 0.8, boxstyle="round,pad=0.02",
                              facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(conv_box)
    ax.text(13.05, 2.6, '7×7 卷积', ha='center', va='center', fontsize=11, fontweight='bold')

    # 向下箭头
    ax.annotate('', xy=(13.05, 1.8), xytext=(13.05, 2.0),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # Sigmoid
    sig_s = FancyBboxPatch((12.25, 1.2), 1.6, 0.6, boxstyle="round,pad=0.02",
                           facecolor='white', edgecolor='black', linewidth=1.8)
    ax.add_patch(sig_s)
    ax.text(13.05, 1.5, 'Sigmoid', ha='center', va='center', fontsize=11, fontweight='bold')

    # 空间注意力输出箭头
    ax.annotate('', xy=(13.05, 0.8), xytext=(13.05, 1.0),
                arrowprops=dict(arrowstyle='->', lw=1.8, color='black'))

    # 6. 逐元素乘法2
    mult2_box = patches.Rectangle((15.2, 5.7), 1.3, 1.2, facecolor='white', edgecolor='black', linewidth=2.5)
    ax.add_patch(mult2_box)
    ax.text(15.85, 6.3, '逐元素', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(15.85, 5.9, '乘法', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(15.85, 5.5, '×', ha='center', va='center', fontsize=14, fontweight='bold')

    # 箭头 空间注意力 -> 乘法
    ax.annotate('', xy=(15.2, 6.3), xytext=(14.8, 6.3),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='black'))

    # 箭头 中间特征图 -> 乘法（跳跃连接）
    ax.annotate('', xy=(15.2, 5.5), xytext=(10.8, 5.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='black', linestyle='dashed'))
    ax.text(13.0, 5.2, '跳跃连接', ha='center', va='center', fontsize=10, color='#333333')

    # 7. 输出特征图
    output_box = FancyBboxPatch((17.0, 5.5), 1.8, 1.6, boxstyle="round,pad=0.05",
                                facecolor='white', edgecolor='black', linewidth=2.5, linestyle='--')
    ax.add_patch(output_box)
    ax.text(17.9, 6.3, "输出特征图", ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(17.9, 5.9, "F'' =", ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(17.9, 5.5, "M_S(F') × F'", ha='center', va='center', fontsize=10, fontweight='bold')

    # 箭头 乘法 -> 输出
    ax.annotate('', xy=(17.0, 6.3), xytext=(16.5, 6.3),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='black'))

    # ==================== 图例 ====================
    legend_y = 0.3
    ax.plot([2, 3], [legend_y, legend_y], 'k-', linewidth=2, solid_capstyle='round')
    ax.text(3.2, legend_y, '正常流程', ha='left', va='center', fontsize=11, color='black')

    ax.plot([7, 8], [legend_y, legend_y], 'k--', linewidth=2, solid_capstyle='round')
    ax.text(8.2, legend_y, '跳跃连接', ha='left', va='center', fontsize=11, color='black')

    rect = patches.Rectangle((12, legend_y - 0.15), 0.5, 0.3, facecolor='#F0F0F0', edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(12.7, legend_y, '注意力模块边界', ha='left', va='center', fontsize=11, color='black')

    # 添加压缩比标注
    ax.text(5.05, 3.4, '↓ 通道压缩比 r=16', ha='center', va='center', fontsize=10, color='#333333')

    plt.tight_layout()
    plt.savefig('cbam_diagram_blackwhite.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("图片已保存为 cbam_diagram_blackwhite.png")


if __name__ == "__main__":
    draw_cbam_diagram()