import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
from data import CLASS_NAMES


def set_style():
    """Set matplotlib style for consistent report figures (revtex one-column ≈ 3.4 in)."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['mathtext.fontset'] = 'cm'
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 7
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'


def plot_heatmap(values, x_labels, y_labels, x_name, y_name, fmt=".3f", ax=None, vmin=None, vmax=None, cbar=False, best=None, title=None):
    ax = ax if ax is not None else plt.gca()
    sns.heatmap(values, annot=True, fmt=fmt, xticklabels=x_labels,
                yticklabels=y_labels, cmap="viridis", ax=ax, vmin=vmin, vmax=vmax, 
                cbar=cbar, annot_kws={"fontsize": 11})
    
    if best is not None:
        i, j = best
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor='black', lw=1.5))
    
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    if title is not None:
        ax.set_title(title)
    return ax


def plot_confusion(cm, class_labels=CLASS_NAMES, ax=None, cbar=False):
    ax = ax if ax is not None else plt.gca()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
        cbar=cbar,
        annot_kws={"fontsize": 7}
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    return ax


def plot_roc(y_true, y_proba, ax=None):
    """Plot ROC curves (one-vs-rest for each class)."""
    ax = ax if ax is not None else plt.gca()
    
    n_classes = y_proba.shape[1]
    
    for k in range(n_classes):
        y_k = (y_true == k).astype(int)
        fpr, tpr, _ = roc_curve(y_k, y_proba[:, k])
        auc = roc_auc_score(y_k, y_proba[:, k])
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[k]} (AUC = {auc:.3f})", lw=1)
    
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)
    return ax