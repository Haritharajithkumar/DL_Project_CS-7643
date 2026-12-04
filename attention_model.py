"""
Attention Model - Clone-level prediction using cell-level features

1. Import required libraries and data
   - Import NumPy and PyTorch.
   - Import neural network components.
   - Load model hyperparameters from the configuration file.
   - Load cell-level PCA features, masks, clone sizes,
     cross-validation folds and treated cell counts.

2. Build the attention model (SetAttnLog)
   - Define a neural network that processes cells within each clone.
   - Initialize a learnable bias for each treatment.
   - Apply dropout, linear transformation and layer normalization
     to the cell-level features.
   - Use Transformer encoder layers to learn relationships
     between cells within a clone.
   - Apply attention pooling to combine cell-level information
     into a single clone-level representation.
   - Create separate prediction heads for each treatment.
   - Combine predictions with log-transformed clone size.

3. Define the ranking loss
   - Compare predicted values between pairs of clones.
   - Identify clone pairs based on their actual treated cell counts.
   - Encourage the model to preserve the correct ranking of clones.
   - Calculate the average ranking loss across treatments.

4. Apply cell dropout
   - Randomly mask some cells during training.
   - Prevent the model from relying too heavily on a small
     number of cells.
   - Ensure that every clone retains at least one available cell.

5. Standardize cell-level features
   - Calculate feature standard deviations using training clones only.
   - Scale training and testing cell features using the same values.
   - Apply the cell mask to ignore padded positions.

6. Train the attention model and make predictions
   - Estimate initial treatment-specific biases.
   - Train multiple models using different random seeds.
   - Split training clones into training and validation sets.
   - Initialize the attention model and AdamW optimizer.
   - Apply log transformation to treated cell counts.
   - Train using mean squared error loss and optional ranking loss.
   - Apply gradient clipping to stabilize training.
   - Evaluate performance on validation clones.
   - Use early stopping to prevent overfitting.
   - Restore the best model weights.
   - Predict treated cell counts for testing clones.
   - Average predictions across multiple random seeds.

7. Perform cross-validation
   - Iterate through the cross-validation folds.
   - Standardize cell-level features separately for each fold.
   - Prepare cell masks and clone sizes for training and testing.
   - Train the attention model and generate predictions.
   - Store predictions for all testing clones.
   - Return the final cross-validation predictions.


Function descriptions
---------------------

SetAttnLog
   - Defines the attention based neural network.
   - Processes the cells belonging to each clone.
   - Combines cell level information into a clone level representation.
   - Produces a separate prediction for each treatment.

rank_loss_t
   - Calculates a ranking loss for treatment predictions.
   - Compares pairs of clones using their actual treated cell counts.
   - Penalizes predictions that place clones in the wrong order.

cell_dropout
   - Randomly masks cells in each clone during training.
   - Acts as data augmentation and reduces dependence on individual cells.
   - Ensures that at least one cell remains available for each clone.

standardize
   - Calculates feature scaling values from the training clones.
   - Applies the same scaling to training and testing cell features.
   - Prevents information from the test set from influencing scaling.

fit_predict
   - Trains the attention model and predicts treated cell counts.
   - Uses a training and validation split for early stopping.
   - Supports training with multiple random seeds.
   - Returns predictions averaged across the trained models.

run_attention
   - Performs cross-validation using the predefined folds.
   - Prepares standardized features, masks and clone sizes for each fold.
   - Calls fit_predict to train the model and predict held-out clones.
   - Combines predictions from all folds into one prediction array.
"""


# attention part of the ensemble
# set attention on the cells in a clone, log count loss + rank loss

import numpy as np
import torch, torch.nn as nn
from config import RANK_W, LR, WIDTH, DROPOUT, N_SEEDS, EPOCHS
from data import (clone_cell_pcs,mask, logs_all, folds, treated_clone_counts,treated_samples)

class SetAttnLog(nn.Module):
    def __init__(self, din, T, init_b, d=32, heads=4, drop=0.3, layers=1):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(init_b, dtype=torch.float32))
        self.embed = nn.Sequential(nn.Dropout(0.1), nn.Linear(din, d), nn.LayerNorm(d))
        if layers and layers > 0:
            layer = nn.TransformerEncoderLayer(d, heads, 2*d, drop, batch_first=True, norm_first=True)
            self.encode = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            self.encode = nn.Identity()
        self.query = nn.Parameter(torch.randn(1, 1, d) *0.1)
        self.multihead_pooling = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.heads = nn.ModuleList()
        for treatment in range(T):
            # Each prediction head takes the clone representation (d features)
            # and produces one predicted value
            prediction_head = nn.Linear(d, 1)
            # Add the prediction head to the ModuleList
            self.heads.append(prediction_head)
        for i in self.heads:
            nn.init.zeros_(i.weight)
            nn.init.zeros_(i.bias)

    def forward(self, X, M, logsize):
        if isinstance(self.encode, nn.Identity):
            feature_vector = self.embed(X)
        else:
            feature_vector = self.encode(self.embed(X), src_key_padding_mask=M)
        p, _ = self.multihead_pooling(self.query.expand(len(X), -1, -1), feature_vector, feature_vector, key_padding_mask=M)
        rep = p.squeeze(1)
        # Generate predictions separately for each treatment
        treatment_predictions = [head(rep) for head in self.heads]
        # Combine treatment predictions into one matrix
        # Shape: (batch_size, number_of_treatments)
        treatment_predictions = torch.cat(treatment_predictions, dim=1)
        # Add log-transformed clone size as the baseline
        clone_size_baseline = logsize[:, None]
        # Add treatment-specific learnable bias
        treatment_bias = self.bias
        # Calculate final predicted log-counts
        final_predictions = (clone_size_baseline+ treatment_bias+ treatment_predictions)
        return final_predictions

def rank_loss_t(logmu, y):
    total, cnt = 0.0, 0
    for j in range(y.shape[1]):
        diff = logmu[:, j, None] - logmu[None, :, j]
        mask = (y[:, j, None] - y[None, :, j]) > 0
        if mask.any():
            total = total + torch.nn.functional.softplus(-diff[mask]).mean()
            cnt += 1
    return total / max(cnt, 1)

def cell_dropout(M, p):
    if p <= 0:
        return M
    M2 = M | (torch.rand(M.shape) < p)
    dead = M2.all(1)
    if dead.any():
        M2[dead] = M[dead]
    return M2

def standardize(train_idx, test_idx):
    # Calculate the standard deviation of each feature
    # using only valid (non-padded) cells from training clones.
    # Add a small value (1e-6) to avoid division by zero.
    feature_std = clone_cell_pcs[train_idx][~mask[train_idx]].std(0) + 1e-6
    # Define a function to standardize cell-level features
    def scale_features(indices):
        # Divide each feature by its training standard deviation
        standardized_features = clone_cell_pcs[indices] / feature_std
        # Create a mask to identify valid cells
        # Expand the mask to match the feature dimension
        valid_cell_mask = (~mask[indices])[..., None]
        # Set padded cell features to zero
        standardized_features = standardized_features * valid_cell_mask
        # Convert the standardized features into a PyTorch float32 tensor
        return torch.tensor(standardized_features,dtype=torch.float32)
    # Standardize training and testing features using the same
    # standard deviations calculated from training clones
    standardized_train = scale_features(train_idx)
    standardized_test = scale_features(test_idx)
    # Return standardized training and testing features
    return standardized_train, standardized_test

def fit_log_predict(Xtr, Mtr, ltr, Ytr, Xte, Mte, lte, seeds=N_SEEDS, epochs=EPOCHS, lr=LR, wd=1e-2, cdrop=0.3, rank_w=RANK_W, d=WIDTH, drop=DROPOUT, layers=1):
    init_b = np.log(Ytr.numpy().sum(0) / np.exp(ltr.numpy()).sum() + 1e-6)
    mus = 0
    for sd in range(seeds):
        g = np.random.default_rng(sd)
        torch.manual_seed(sd)
        perm = g.permutation(len(Xtr))
        nv = max(8, int(0.15 * len(Xtr)))
        va, fi = perm[:nv], perm[nv:]
        net = SetAttnLog(Xtr.shape[-1], treated_samples, init_b, d=d, heads=4, drop=drop, layers=layers)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        tgt = torch.log1p(Ytr)
        best, state, bad = 1e18, None, 0
        for ep in range(epochs):
            net.train()
            for b in np.array_split(g.permutation(fi), max(1, len(fi) // 64)):
                logmu = net(Xtr[b], cell_dropout(Mtr[b], cdrop), ltr[b])
                loss = torch.nn.functional.mse_loss(logmu, tgt[b])
                if rank_w:
                    loss = loss + rank_w * rank_loss_t(logmu, Ytr[b])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                logmu = net(Xtr[va], Mtr[va], ltr[va])
                v = torch.nn.functional.mse_loss(logmu, tgt[va]).item()
                if rank_w:
                    v = v + rank_loss_t(logmu, Ytr[va]).item()
            if v < best - 1e-4:
                best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 12:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            logmu = net(Xte, Mte, lte)
        mus = mus + torch.exp(logmu).numpy() / seeds
    return mus

def cv_logattn(seeds=N_SEEDS, epochs=EPOCHS, lr=LR, wd=1e-2, cdrop=0.3, rank_w=RANK_W, d=WIDTH, drop=DROPOUT, layers=1):
    pred = np.zeros_like(treated_clone_counts)
    for tr, te in folds:
        Xtr, Xte = standardize(tr, te)
        Mtr, Mte = torch.tensor(mask[tr]), torch.tensor(mask[te])
        pred[te] = fit_log_predict(Xtr, Mtr, logs_all[tr], torch.tensor(treated_clone_counts[tr]),
                                   Xte, Mte, logs_all[te], seeds, epochs, lr, wd, cdrop, rank_w, d, drop, layers)
    return pred
