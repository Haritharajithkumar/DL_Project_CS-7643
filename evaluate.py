"""
Evaluation Metrics - Spearman Correlation and Within-Clone AUROC

1. Import required libraries and data
   - Import NumPy for numerical calculations.
   - Import Spearman correlation from SciPy.
   - Import AUROC calculation from scikit-learn.
   - Load actual treated cell counts, cross-validation folds
     and the number of treatments.

2. Calculate Spearman correlation (sp_mean)
   - Compare predicted and actual treated cell counts
     separately for each treatment.
   - Calculate Spearman rank correlation for each treatment.
   - Skip treatments where predictions have no variation.
   - Calculate the mean Spearman correlation across treatments,
     ignoring NaN values.
   - Return the overall mean and individual treatment scores.

3. Calculate within-clone AUROC (within_auroc)
   - Convert actual treated cell counts into binary detection labels.
   - Evaluate how well predictions distinguish detected and
     undetected treatments within each clone.
   - Consider only clones detected in at least one but not
     all six treatments.
   - Calculate AUROC separately for each eligible clone.
   - Calculate the mean AUROC across all eligible clones.
   - Calculate the mean AUROC separately for each fold.
   - Return the overall mean, fold-wise scores and individual
     clone-level AUROC scores.


Function descriptions
---------------------

sp_mean
   - Calculates Spearman rank correlation between actual and
     predicted treated cell counts.
   - Computes correlation separately for each treatment.
   - Skips treatments with constant predictions.
   - Returns the overall mean correlation and individual
     treatment-wise correlations.

within_auroc
   - Calculates AUROC within each clone across treatments.
   - Converts actual treated cell counts into binary detection labels.
   - Evaluates only clones detected in some but not all six treatments.
   - Calculates AUROC for each eligible clone.
   - Returns the overall mean AUROC, fold-wise mean AUROCs
     and individual clone-level AUROC scores.
"""


# spearman and auroc, same way as in the old code

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from data import treated_clone_counts, folds, treated_samples

def sp_mean(pred, Y= treated_clone_counts):
    vals = []
    for j in range(treated_samples):
        if np.std(pred[:, j]):
            vals.append(spearmanr(Y[:, j], pred[:, j]).correlation)
        else:
            vals.append(np.nan)
    return float(np.nanmean(vals)), [round(float(v), 3) for v in vals]

def within_auroc(pred):
    # mean over clones, only clones that are detected in some but not all treatments count
    Ydet = ( treated_clone_counts > 0).astype(int)
    vals = []
    fold_means = []
    for tr, te in folds:
        fv = []
        for i in te:
            y = Ydet[i]
            if 0 < y.sum() < 6:
                fv.append(roc_auc_score(y, pred[i]))
        fold_means.append(float(np.mean(fv)))
        vals.extend(fv)
    return float(np.mean(vals)), [round(float(v), 4) for v in fold_means], vals
