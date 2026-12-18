# LLM-assisted (GitHub Copilot and Claude): an LLM was used to generate code for the dataset figure.
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def plot_class_examples(x_train, y_train, seed=2026, path="fig_examples.pdf"):
    """x_train: (N, 28, 28) or (N, 784) raw pixels 0-255, y_train: (N,) labels 0-9."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 5, figsize=(3.4, 1.8))
    for k, ax in enumerate(axes.flat):
        idx = rng.choice(np.flatnonzero(y_train == k))
        ax.imshow(x_train[idx].reshape(28, 28), cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(CLASS_NAMES[k])
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.subplots_adjust(hspace=0.35, wspace=0.05)
    fig.savefig(path, bbox_inches="tight")


from data import load_cv_data_fashion_mnist
from datasetfigure import plot_class_examples

(x_train, y_train), _ = load_cv_data_fashion_mnist()
plot_class_examples(x_train, y_train, path="../figures/fig_examples.pdf")