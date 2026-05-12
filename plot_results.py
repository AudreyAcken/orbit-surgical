import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

models = ["Privileged MLP\n(Baseline)", "CNN PPO\n(RGB Only)", "Distillation\n(CNN + Teacher)"]
colors = ["#2196F3", "#F44336", "#4CAF50"]

lift_success = [98.0, 4.0, 68.0]
lifted_steps = [76.6, 2.8, 24.7]
mean_return  = [43.48, 10.90, 14.85]
std_return   = [12.35, 5.68, 16.54]

x = np.arange(len(models))
fig = plt.figure(figsize=(13, 4.5))
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

# --- Left: Lift Success Rate ---
ax1 = fig.add_subplot(gs[0])
bars = ax1.bar(x, lift_success, color=colors, alpha=0.85, width=0.5)
for bar, val in zip(bars, lift_success):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
             f"{val:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9.5)
ax1.set_ylabel("Lift Success Rate (%)", fontsize=11)
ax1.set_ylim(0, 115)
ax1.set_title("Lift Success Rate", fontsize=12)
ax1.yaxis.grid(True, linestyle="--", alpha=0.5)
ax1.set_axisbelow(True)

# --- Center: Mean Lifted Steps ---
ax2 = fig.add_subplot(gs[1])
bars2 = ax2.bar(x, lifted_steps, color=colors, alpha=0.85, width=0.5)
for bar, val in zip(bars2, lifted_steps):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f"{val:.1f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=9.5)
ax2.set_ylabel("Avg Steps Lifted / 100", fontsize=11)
ax2.set_ylim(0, 100)
ax2.set_title("Avg Steps Above 2 cm", fontsize=12)
ax2.yaxis.grid(True, linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)

# --- Right: Mean Episode Return ---
ax3 = fig.add_subplot(gs[2])
bars3 = ax3.bar(x, mean_return, yerr=std_return, capsize=7, color=colors, alpha=0.85,
                error_kw={"elinewidth": 2, "ecolor": "black"}, width=0.5)
ax3.set_xticks(x)
ax3.set_xticklabels(models, fontsize=9.5)
ax3.set_ylabel("Mean Episode Return", fontsize=11)
ax3.set_ylim(0, 70)
ax3.set_title("Mean Episode Return", fontsize=12)
ax3.yaxis.grid(True, linestyle="--", alpha=0.5)
ax3.set_axisbelow(True)

fig.suptitle("Needle Lift Policy Comparison  (50 evaluation episodes)", fontsize=13, y=1.02)
plt.savefig("paper/figures/results_comparison.png", dpi=150, bbox_inches="tight")
print("Saved to paper/figures/results_comparison.png")
