import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Create figure
fig, ax = plt.subplots(figsize=(8,10))

# Define layers (input first at top, output last at bottom)
layers = [
    ("Input\n(batch, max_seq)", "lightgrey"),
    ("Embedding\n(max_seq, 100)", "skyblue"),
    ("SpatialDropout1D\n(rate=0.2)", "orange"),
    ("BiLSTM\n(64 units)", "lightgreen"),
    ("BatchNorm", "yellow"),
    ("Dense(64, ReLU, L2)", "violet"),
    ("Dropout(0.5)", "orange"),
    ("Dense(32, ReLU, L2)", "violet"),
    ("Dropout(0.25)", "orange"),
    ("Dense(num_classes, Softmax)", "red"),
    ("Output\n(probabilities)", "lightgrey")
]

# Draw boxes top to bottom
y = 1.0
for name, color in layers:
    rect = mpatches.FancyBboxPatch(
        (0.2, y), 0.6, 0.07, boxstyle="round,pad=0.02",
        edgecolor="black", facecolor=color
    )
    ax.add_patch(rect)
    ax.text(0.5, y+0.035, name, ha="center", va="center", fontsize=10, wrap=True)
    y -= 0.12  # step down

# Draw arrows downward
for i in range(len(layers)-1):
    y_start = 1.0 - i*0.12
    y_end = 1.0 - (i+1)*0.12
    ax.annotate("",
                xy=(0.5, y_end+0.07), xycoords="data",
                xytext=(0.5, y_start), textcoords="data",
                arrowprops=dict(arrowstyle="->", lw=1.5))

# Format plot
ax.set_xlim(0,1)
ax.set_ylim(y-0.1, 1.1)
ax.axis("off")

# Save image
output_path = "lstm_architecture_diagram_topdown.png"
plt.savefig(output_path, bbox_inches="tight")
plt.close()

output_path
