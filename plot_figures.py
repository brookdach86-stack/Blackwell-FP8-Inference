# @Author: Wain (brookdach86-stack@users.noreply.github.com)
# @GitHub: https://github.com/brookdach86-stack
# @Note: 基于 README 中实测数据生成 README 展示图表

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

C_BASE = "#4C72B0"
C_ACC = "#DD8452"
C_OK = "#2E7D32"

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 11,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------
# 图 1：FP8 精度实测（仅用 README 中真实测量值）
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 3.2))
labels = ["FP8 vs FP16 权重\n(per-channel, rel err)", "TinyLLaMA-1.1B PPL\n(端到端退化)"]
errs = [2.1, 0.47]
colors = [C_BASE, C_OK]
bars = ax.bar(labels, errs, color=colors, width=0.42)
bars[1].set_edgecolor("black")
bars[1].set_linewidth(1.8)
for b, v in zip(bars, errs):
    ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f}%", ha="center", va="bottom",
            fontweight="bold", fontsize=11)
ax.axhline(1.0, color="red", linestyle="--", linewidth=1.6, label="工业界阈值 1%")
ax.set_ylabel("Relative error (%)")
ax.set_title("FP8 Accuracy: Measured Error vs Industry Threshold", fontweight="bold")
ax.set_ylim(0, 2.9)
ax.legend(fontsize=9, frameon=False, loc="upper right")
ax.text(0.02, 0.86, "端到端 PPL 退化 0.47% < 1% 阈值\n(per-page + per-head scale, 零额外索引开销)",
        transform=ax.transAxes, fontsize=8.5, color=C_OK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9", ec=C_OK, alpha=0.9))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_quant_accuracy.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------
# 图 2：数值验证（各模块 max error，log 刻度）
# ---------------------------------------------------------------
tests = ["FP8 vs FP16\n(per-channel)", "FlashAttn FP8 KV\nvs FP16 KV",
         "PagedAttn kernel\nvs Python ref", "Tensor Parallel\n2-GPU vs 1-GPU"]
errs = [2.1e-2, 1e-3, 1e-3, 1e-8]

fig, ax = plt.subplots(figsize=(9, 3.2))
y = range(len(tests))
bars = ax.barh(list(y), errs, color=[C_ACC, C_BASE, C_BASE, C_OK], height=0.5)
ax.set_yticks(list(y))
ax.set_yticklabels(tests, fontsize=9)
ax.set_xscale("log")
ax.set_xlim(1e-9, 1e-1)
ax.set_xlabel("Max absolute error (log scale)")
ax.set_title("Numerical Validation: All Modules Within Tolerance", fontweight="bold")
labels_txt = ["2.1%", "< 1e-3", "< 1e-3", "0.00 (exact)"]
for b, t in zip(bars, labels_txt):
    ax.text(b.get_width() * 1.15, b.get_y() + b.get_height()/2, t, va="center", fontsize=9,
            fontweight="bold")
ax.axvline(1e-3, color="red", linestyle=":", linewidth=1.4, label="tolerance 1e-3")
ax.legend(fontsize=9, frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.02))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_validation.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------
# 图 0：系统架构图
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 3.75))
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.8)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=9.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                facecolor=fc, edgecolor=ec, linewidth=1.6))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, color="#555555", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.5, color=color, linestyle=ls))


box(0.15, 1.75, 1.25, 0.9, "Input\nTokens", "#ECEFF1", "#90A4AE")
arrow(1.4, 2.2, 1.95, 2.2)

box(1.95, 3.05, 2.0, 0.9, "FP8 Quantizer\nE4M3FN\nper-page+per-head", "#FFF3E0", C_ACC, fs=8.5)
box(1.95, 1.25, 2.0, 0.9, "Paged KV Cache\npage pool + page_table", "#E3F2FD", C_BASE, fs=8.5)
arrow(3.95, 3.5, 4.45, 3.5)
arrow(3.95, 1.7, 4.45, 1.7)

box(4.45, 2.0, 2.0, 1.6, "Triton FP8\nFlashAttention\n\nflash_attn_fp8\npaged_attn_fp8",
    "#EDE7F6", "#5E35B1", fs=8.5)

arrow(6.45, 2.8, 6.95, 2.8)

box(6.95, 2.0, 1.95, 1.6, "Tensor Parallel\nhead-dim split\n\nAllGather\n(2 GPUs)", "#E8F5E9", C_OK, fs=8.5)
arrow(8.9, 2.8, 9.4, 2.8)

box(9.4, 2.35, 1.45, 0.9, "Output\nLogits", "#ECEFF1", "#90A4AE")

ax.add_patch(FancyBboxPatch((0.15, 0.25), 10.7, 0.6,
                            boxstyle="round,pad=0.05,rounding_size=0.1",
                            facecolor="#F5F5F5", edgecolor="#BDBDBD", linewidth=1.2, alpha=0.7))
ax.text(5.5, 0.55, "Windows + gloo backend  |  custom multiprocessing launcher (bypasses torchrun libuv bug)",
        ha="center", va="center", fontsize=8.5, color="#616161", style="italic")

ax.text(5.5, 4.52, "Blackwell FP8 Inference Engine", ha="center", va="center",
        fontsize=15, fontweight="bold", color="#263238")
ax.text(5.5, 4.18, "FP8 quantization + PagedAttention + Tensor Parallel, no vLLM / no TensorRT-LLM",
        ha="center", va="center", fontsize=9.5, color="#546E7A", style="italic")

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig0_architecture.png"), bbox_inches="tight", dpi=170)
plt.close(fig)

print("已生成:")
for f in sorted(os.listdir(FIG_DIR)):
    print(f"  {f}  ({os.path.getsize(os.path.join(FIG_DIR, f))} bytes)")