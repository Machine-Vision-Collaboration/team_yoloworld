import matplotlib.pyplot as plt

# =========================
# 数据
# =========================
models = ["Original\nFine-tuned", "CAS", "CBAM"]

# 负样本测试结果：FP/image
# 如果你后面重新跑了 negative_test，把这里改成新结果即可
fp_per_image = [0.24, 0.18, 0.08]

# =========================
# 画图
# =========================
fig, ax = plt.subplots(figsize=(6.6, 4.5))

bars = ax.bar(models, fp_per_image)

ax.set_title("False Positive Rate on Negative Test Set")
ax.set_xlabel("Model")
ax.set_ylabel("FP/image")
ax.set_ylim(0, max(fp_per_image) * 1.35)

# 柱子上方标数值
for bar, value in zip(bars, fp_per_image):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.grid(axis="y", linestyle="--", alpha=0.35)
fig.tight_layout()

fig.savefig("negative_fp_bar.png", dpi=300, bbox_inches="tight")
plt.show()

print("图像已保存为：negative_fp_bar.png")