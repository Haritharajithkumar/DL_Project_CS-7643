"""
Ensemble Model - Ridge and Attention Prediction Averaging

1. Import required libraries and modules
   - Import JSON for saving evaluation results.
   - Import time for measuring total execution time.
   - Import NumPy for numerical calculations and saving predictions.
   - Import AUROC calculation from scikit-learn.
   - Load clone information, treatment names and actual treated counts.
   - Import Ridge and Attention model training functions.
   - Import evaluation metrics and plotting functions.
   - Suppress warning messages during execution.

2. Initialize the training process
   - Record the starting time.
   - Print the total number of clones and available treatments.
   - Prepare the Ridge and Attention models for execution.

3. Train the Ridge model
   - Run the Ridge model with alpha = 200.
   - Generate cross-validation predictions for all clones.
   - Store the predictions in pred_ridge.

4. Train the Attention model
   - Run the log-count attention model using five random seeds.
   - Use ranking loss weight = 4.0.
   - Set learning rate = 0.002.
   - Set hidden dimension = 32.
   - Set dropout = 0.3.
   - Use one attention layer.
   - Generate cross-validation predictions for all clones.
   - Calculate the Attention model's Spearman correlation.

5. Create the ensemble model (ensemble_mu)
   - Combine Ridge and Attention predictions by taking their
     element-wise average.
   - Calculate ensemble predictions as:
         pred_mu = (pred_ridge + pred_attn) / 2
   - Save the ensemble predictions as a NumPy file.
   - This ensemble gives equal weight to both models.

6. Evaluate ensemble predictions
   - Calculate the mean Spearman correlation across treatments.
   - Calculate treatment-wise Spearman correlations.
   - Calculate within-clone AUROC across eligible clones.
   - Calculate fold-wise mean AUROC.
   - Count the number of clones included in AUROC evaluation.
   - Calculate pooled AUROC across all clone-treatment pairs.
   - Use pooled AUROC for visualization only, not as the reported
     within-clone AUROC metric.
   - Print all evaluation results.

7. Generate report plots
   - Pass ensemble predictions and evaluation metrics to make_plots.
   - Generate observed vs predicted scatter plots.
   - Generate treatment-wise Spearman bar plots.
   - Generate per-clone AUROC distribution plots.
   - Generate the pooled ROC curve.
   - Save all plots in the plots directory.

8. Save final results
   - Store the model name and ensemble definition.
   - Save the total number of clones and treatments.
   - Save overall and treatment-wise Spearman correlations.
   - Save within-clone mean AUROC and fold-wise AUROC.
   - Save the number of evaluable clones.
   - Save pooled AUROC for reference.
   - Calculate and record total execution time in minutes.
   - Write all results to a JSON file with indentation.
   - Print the final results and completion message.


Function descriptions
---------------------

run_ridge
   - Trains the Ridge regression model using cross-validation.
   - Uses alpha = 200 for regularization.
   - Returns predictions for all clones and treatments.

cv_logattn
   - Trains the attention-based log-count model using cross-validation.
   - Uses five random seeds and the specified hyperparameters.
   - Returns predictions for all clones and treatments.

sp_mean
   - Calculates mean Spearman correlation across treatments.
   - Returns the overall mean and treatment-wise correlations.

within_auroc
   - Calculates AUROC separately within each eligible clone.
   - Returns mean AUROC, fold-wise AUROCs and individual clone AUROCs.

make_plots
   - Generates four report plots using ensemble predictions.
   - Saves all plots in the plots directory.

Main execution block
   - Runs the Ridge and Attention models.
   - Combines their predictions into ensemble_mu.
   - Evaluates ensemble performance.
   - Generates report plots.
   - Saves predictions and evaluation results.
   - Records total execution time.
"""


# run only ensemble_mu
# ensemble_mu = (ridge + attention) / 2
# run from this folder: python train_ensemble.py
import warnings
warnings.filterwarnings("ignore")
import json, time
import numpy as np
from sklearn.metrics import roc_auc_score
from data import clones, treated, treated_clone_counts
from ridge_model import run_ridge
from attention_model import cv_logattn
from evaluate import sp_mean, within_auroc
from plots import make_plots


if __name__ == "__main__":
    t0 = time.time()
    print("clones:", len(clones), "treatments:", treated, flush=True)
    pred_ridge = run_ridge(200)
    pred_attn = cv_logattn(seeds=5, rank_w=4.0, lr=0.002, d=32, drop=0.3, layers=1)
    m_attn, per_attn = sp_mean(pred_attn)
    # print(f"logattn rank4 5seeds mean Spearman {m_attn:.4f} per {per_attn}", flush=True)
    print("------------------------------------------------------------")
    # model
    pred_mu = (pred_ridge + pred_attn) / 2.0
    np.save("pred_ensemble_mu.npy", pred_mu)
    m_mu, per_mu = sp_mean(pred_mu)
    print(f"RESULT ensemble_mu mean Spearman {m_mu:.4f} per {per_mu}", flush=True)
    auroc_mean, auroc_folds, auroc_vals = within_auroc(pred_mu)
    print(f"RESULT AUROC ensemble_mu {auroc_mean:.4f} folds {auroc_folds} evaluable {len(auroc_vals)}", flush=True)

    pooled_auroc = float(roc_auc_score((treated_clone_counts > 0).astype(int).ravel(), pred_mu.ravel()))
    print(f"pooled AUROC ensemble_mu {pooled_auroc:.4f} (for plot only, not the reported metric)", flush=True)

    make_plots(pred_mu, per_mu, auroc_vals, pooled_auroc, auroc_mean)
    print("------------------------------------------------------------")

    result = {
        "model": "ensemble_mu",
        "definition": "(Ridge + log-count set attention) / 2",
        "clones": int(len(clones)),
        "treatments": treated,
        "spearman_ensemble_mu_mean": m_mu,
        "spearman_ensemble_mu_per_treatment": per_mu,
        "auroc_ensemble_mu_within_clone_mean": auroc_mean,
        "auroc_ensemble_mu_folds": auroc_folds,
        "auroc_ensemble_mu_n_evaluable": int(len(auroc_vals)),
        "auroc_ensemble_mu_pooled": pooled_auroc,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open("results_ensemble_mu.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=4), flush=True)
