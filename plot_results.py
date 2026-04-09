import matplotlib.pyplot as plt

strategies = ["Zero-shot", "Structured", "Few-shot", "Safety"]
accuracy = [57.0, 51.0, 59.0, 51.0]
latency = [6.35, 6.09, 6.79, 6.31]

# Figure 1: Accuracy
plt.figure(figsize=(6.2, 3.8))
bars = plt.bar(strategies, accuracy)
plt.ylabel("Accuracy (%)")
plt.xlabel("Prompting Strategy")
plt.ylim(0, 70)
plt.title("Accuracy by Prompting Strategy")
for bar, val in zip(bars, accuracy):
    plt.text(bar.get_x() + bar.get_width()/2, val + 0.8, f"{val:.1f}",
             ha="center", va="bottom")
plt.tight_layout()
plt.savefig("figure_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()

# Figure 2: Latency
plt.figure(figsize=(6.2, 3.8))
bars = plt.bar(strategies, latency)
plt.ylabel("Average Latency (s)")
plt.xlabel("Prompting Strategy")
plt.title("Average Latency by Prompting Strategy")
for bar, val in zip(bars, latency):
    plt.text(bar.get_x() + bar.get_width()/2, val + 0.05, f"{val:.2f}",
             ha="center", va="bottom")
plt.tight_layout()
plt.savefig("figure_latency.png", dpi=300, bbox_inches="tight")
plt.show()