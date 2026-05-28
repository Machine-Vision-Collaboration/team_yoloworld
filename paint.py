import matplotlib.pyplot as plt

# =========================
# 数据
# =========================
models = ["Original\nFine-tuned", "CAS", "CBAM"]

# 真实目标总数
true_total = 83

# 人工核验后的正确检出数
correct_detected = [78, 82, 63]

# 计算漏检数和漏检率
miss_count = [true_total - x for x in correct_detected]
miss_rate = [x / true_total for x in miss_count]

# =========================
# 图1：正确检出数量柱状图
# =========================
fig, ax = plt.subplots(figsize=(6.6, 4.5))

bars = ax.bar(models, correct_detected)

# 真实目标总数参考线
ax.axhline(true_total, linestyle="--", linewidth=1.5)
ax.text(
    2.35, true_total + 0.8,
    f"Ground truth total = {true_total}",
    ha="right", va="bottom", fontsize=10
)

ax.set_title("Correct Detections on Positive Test Set")
ax.set_xlabel("Model")
ax.set_ylabel("Correct detections")
ax.set_ylim(0, true_total * 1.25)

# 柱子上方标数值
for bar, value in zip(bars, correct_detected):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value}",
        ha="center", va="bottom", fontsize=11
    )

ax.grid(axis="y", linestyle="--", alpha=0.35)
fig.tight_layout()
fig.savefig("correct_detections_bar.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# 图2：漏检率柱状图
# =========================
fig, ax = plt.subplots(figsize=(6.6, 4.5))

bars = ax.bar(models, miss_rate)

ax.set_title("Miss Rate on Positive Test Set")
ax.set_xlabel("Model")
ax.set_ylabel("Miss rate")
ax.set_ylim(0, max(miss_rate) * 1.35 + 0.02)

# 柱子上方标百分比
for bar, value in zip(bars, miss_rate):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.1%}",
        ha="center", va="bottom", fontsize=11
    )

ax.grid(axis="y", linestyle="--", alpha=0.35)
fig.tight_layout()
fig.savefig("miss_rate_bar.png", dpi=300, bbox_inches="tight")
plt.show()

print("图像已保存为：")
print("1. correct_detections_bar.png")
print("2. miss_rate_bar.png")