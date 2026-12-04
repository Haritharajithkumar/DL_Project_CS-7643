"""
Report Visualization - Ensemble_mu Prediction Plots

1. Import required libraries and data
   - Import NumPy for numerical calculations.
   - Import Matplotlib for creating plots.
   - Set the Matplotlib backend to Agg to generate plots
     without opening interactive windows.
   - Import ROC curve calculation from scikit-learn.
   - Load actual treated cell counts and treatment names.

2. Plot observed vs predicted counts
   - Create a 2 × 3 grid of scatter plots, one for each treatment.
   - Apply log1p transformation to actual and predicted counts.
   - Plot actual counts against predicted counts.
   - Add a diagonal reference line representing perfect predictions.
   - Display the treatment name and its Spearman correlation.
   - Save the figure as an image.

3. Plot Spearman correlation per treatment
   - Create a bar plot showing Spearman correlation for each treatment.
   - Add a horizontal reference line representing the mean
     Spearman correlation.
   - Set the y-axis range from 0 to 0.8.
   - Save the figure as an image.

4. Plot the distribution of per-clone AUROC
   - Create a histogram showing the distribution of AUROC values
     across eligible clones.
   - Use 20 bins over the range from 0 to 1.
   - Add a vertical reference line representing the mean AUROC.
   - Display the mean AUROC and number of evaluated clones.
   - Save the figure as an image.

5. Plot pooled ROC curve
   - Convert actual treated cell counts into binary detection labels.
   - Flatten the actual labels and predicted values across all clones
     and treatments.
   - Calculate the pooled ROC curve using false positive rate
     and true positive rate.
   - Plot the ROC curve and the diagonal random-classifier reference.
   - Display the pooled AUROC in the plot title.
   - Save the figure as an image.
   - Use this plot for visualization only; the reported AUROC
     is the mean of within-clone AUROCs.


Function descriptions
---------------------

make_plots
   - Generates and saves four evaluation plots using ensemble_mu
     predictions.
   - Creates observed vs predicted scatter plots for each treatment.
   - Visualizes treatment-wise Spearman correlations.
   - Displays the distribution of per-clone AUROC values.
   - Generates a pooled ROC curve for visualization.
   - Saves all figures in the plots directory.
"""


# plots for the report, all from the ensemble_mu predictions

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from data import treated_clone_counts, treated

def make_plots(pred, per_spearman, auroc_vals, pooled_auroc, auroc_mean):
    # observed vs predicted, one panel per treatment
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()
    mx = float(np.log1p(treated_clone_counts).max())
    for j, ax in enumerate(axes):
        ax.scatter(np.log1p(treated_clone_counts[:, j]), np.log1p(pred[:, j]), s=8, alpha=0.4)
        ax.plot([0, mx], [0, mx], color="black", linewidth=1)
        ax.set_title(f"{treated[j]}\nSpearman {per_spearman[j]:.3f}")
        ax.set_xlabel("observed log1p count")
        ax.set_ylabel("predicted log1p count")
    fig.tight_layout()
    fig.savefig("plots/ensemble_mu_observed_vs_predicted.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # spearman per treatment
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(treated, per_spearman)
    ax.axhline(np.mean(per_spearman), color="black", linestyle="--", linewidth=1)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Spearman")
    ax.set_title(f"ensemble_mu Spearman per treatment, mean {np.mean(per_spearman):.4f}")
    fig.tight_layout()
    fig.savefig("plots/ensemble_mu_spearman_per_treatment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # distribution of per clone auroc
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(auroc_vals, bins=20, range=(0, 1))
    ax.axvline(auroc_mean, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("per-clone AUROC")
    ax.set_ylabel("clones")
    ax.set_title(f"ensemble_mu per-clone AUROC, mean {auroc_mean:.4f}, n={len(auroc_vals)}")
    fig.tight_layout()
    fig.savefig("plots/ensemble_mu_per_clone_auroc_hist.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # pooled roc, only for the figure, the reported number is the within clone mean
    Ydet_flat = (treated_clone_counts > 0).astype(int).ravel()
    fpr, tpr, _ = roc_curve(Ydet_flat, pred.ravel())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"ensemble_mu pooled ROC, AUROC {pooled_auroc:.4f} (pooled only)")
    fig.tight_layout()
    fig.savefig("plots/ensemble_mu_pooled_roc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
