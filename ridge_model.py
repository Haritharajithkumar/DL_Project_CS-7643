"""
Ridge Regression - Clone-level prediction model

1. Import required libraries and data
   - Import NumPy and machine learning functions.
   - Import Ridge regression, PCA and StandardScaler.
   - Load clone-level features, cross-validation folds and treated cell counts.
   - Import the Spearman correlation evaluation function.

2. Prepare clone-level features
   - Standardize average gene expression features using training data.
   - Apply PCA to reduce gene expression feature dimensions.
   - Transform training and testing data using the fitted PCA.
   - Combine mean PCA features, gene expression PCA features
     and log-transformed clone sizes.
   - Return training and testing feature matrices.

3. Train Ridge regression models
   - Initialize an empty array to store predictions.
   - Iterate through the cross-validation folds.
   - Prepare training and testing features for each fold.
   - Standardize the combined features using training data only.
   - Train a separate Ridge regression model for each treatment.
   - Apply log transformation to the training cell counts.
   - Predict treated cell counts for the testing clones.
   - Convert predictions back to the original count scale.

4. Generate and evaluate predictions
   - Remove negative predictions.
   - Convert predictions to float32.
   - Calculate mean and individual Spearman correlations.
   - Return predicted cell counts for all clones and treatments.

5. Model configuration
   - Use RIDGE_ALPHA to control the regularization strength.
   - Use N_PCS to determine the number of PCA components.
   - Use cross-validation to evaluate predictions on held-out clones.
"""


# ridge part of the ensemble
# features are clone mean pcs + pseudo pcs fitted per fold + log size

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from config import RIDGE_ALPHA, N_PCS
from data import mean_pc, mean_gene_expression, logsize, folds, treated_clone_counts,treated_samples
from evaluate import sp_mean

# Create features for training and testing clones
def prepare_clone_features(train_idx, test_indx):
    # Fit the scaler using training data only
    scaler = StandardScaler()
    scaler.fit(mean_gene_expression[train_idx])
    # Standardize gene expression features for training and testing data
    train_pseudo = scaler.transform(mean_gene_expression[train_idx])
    test_pseudo = scaler.transform(mean_gene_expression[test_indx])
    # Fit PCA using the standardized training data
    pca = PCA(N_PCS, random_state=0)
    pca.fit(train_pseudo)
    # Reduce the dimensionality of training and testing features
    train_pca = pca.transform(train_pseudo)
    test_pca = pca.transform(test_pseudo)
    # Combine mean PCA features, gene expression PCA features,
    # and log clone size into one feature array
    train_features = np.concatenate([mean_pc[train_idx], train_pca, logsize[train_idx, None]], axis=1)
    test_features = np.concatenate([mean_pc[test_indx], test_pca, logsize[test_indx, None]], axis=1)
    # Return training and testing features
    return train_features, test_features

# Run Ridge regression to predict treated cell counts
def run_ridge(alpha=RIDGE_ALPHA):
    # Create an empty array to store predictions
    predictions = np.zeros_like(treated_clone_counts, dtype=np.float64)
    # Go through each cross-validation fold
    for train_indices, test_indices in folds:
        # Prepare training and testing features
        train_features, test_features = prepare_clone_features(train_indices, test_indices)
        # Standardize the features using training data only
        scaler = StandardScaler().fit(train_features)
        train_features = scaler.transform(train_features)
        test_features = scaler.transform(test_features)
        # Predict cell counts for each treatment
        for treatment in range(treated_samples):
            # Log-transform the training cell counts
            train_counts = np.log1p(treated_clone_counts[train_indices, treatment])
            # Create and train the Ridge regression model
            model = Ridge(alpha=alpha)
            model.fit(train_features, train_counts)
            # Predict cell counts for the testing clones
            predictions[test_indices, treatment] = np.expm1(model.predict(test_features))
    # Remove negative predictions and convert to float32
    predictions = np.clip(predictions, 0, None).astype(np.float32)
    # Calculate the mean and individual Spearman correlations
    mean_score, individual_scores = sp_mean(predictions)
    # Print the prediction performance
    # print(
    #     f"Ridge F5 a{alpha} mean Spearman {mean_score:.4f} "
    #     f"per {individual_scores}",
    #     flush=True
    # )
    # Return the predicted cell counts
    return predictions
