"""
Data preprocessing workflow
1. Load raw data
   - Read matrix, feature and barcode files.
   - Create folders for data and cache.
   - Load matrices and save them for reuse.
2. Identify and assign clones
   - Separate Naive and treated samples.
   - Assign lineage barcodes to individual cells.
   - Identify eligible clones based on conditions.
3. Prepare gene expression data
   - Combine gene expression matrices from Naive samples.
   - Keep cells belonging to eligible clones.
   - Normalize counts and apply log transformation.
4. Perform PCA
   - Calculate gene variability.
   - Select highly variable genes.
   - Standardize gene expression.
   - Reduce dimensionality using PCA.
5. Generate clone level features
   - Group cells by clone.
   - Store PCA features for each clone.
   - Calculate average PCA values.
   - Calculate average gene expression per clone.
6. Prepare data for modelling
   - Create cross-validation folds.
   - Convert clone sizes into PyTorch tensors.
   - Prepare the data for downstream analysis. 
"""
from pathlib import Path 
import numpy as np, pandas as pd 
import scipy.io, scipy.sparse as sp 
from sklearn.decomposition import PCA 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold 
import torch 
import gzip 
from config import MIN_CELLS, EXCLUDE, N_PCS, N_HVG, MAXC 
torch.set_num_threads(4)
from pathlib import Path

# ====================================================================================

# 1. Load raw data

samples = {}  #store samples
X, bcs = {}, {} #empty dicts for matrices and barcodes

#load the data and make the clone level features
PROJECT = Path.cwd() 
DATA, CACHE = PROJECT / "extracted", PROJECT / "cache" 
#create folders if they don't exist
for folder in (CACHE, PROJECT/"plots"):
    folder.mkdir(parents=True, exist_ok=True)  


#go through all filtered matrix files
for file in sorted(DATA.glob("*_filtered_matrix.mtx.gz")):
    name = file.name.split("_")[1]  #sample name
    prefix = file.name.replace("_matrix.mtx.gz", "")
    #store matrix, features, and barcodes
    samples[name] = {
        "mtx": file,
        "feat": DATA/f"{prefix}_features.tsv.gz",
        "bc": DATA /f"{prefix}_barcodes.tsv.gz"
    }

#read the features file
features = pd.read_csv(samples[next(iter(samples))]["feat"], sep="\t", header=None, names=["id", "name", "type"])
#genes are rows - Gene Expression
gene_idx = np.where(features["type"].values == "Gene Expression")[0]
#barcodes are rows - Custom
lin_idx = np.where(features["type"].values == "Custom")[0]
#names of barcodes
lin_names = features["name"].values[lin_idx]

# ===============================================================================================================

# 2. Identify and assign clones

# load one sample, use cache if it is there
def get_sample(name):
    cache = CACHE /f"{name}.npz"  #cache file for this sample
    if cache.exists():
        return sp.load_npz(cache).tocsr()
    #open the matrix file and read
    with gzip.open(samples[name]["mtx"], "rb") as f:  
        m = scipy.io.mmread(f) 
    matrix = sp.csr_matrix(m.T)  #transpose and make it sparse (cells by genes)
    sp.save_npz(cache, matrix) 
    return matrix 

 
#get gene expression data and cell barcodes for each sample
for sample in samples:
    X[sample] = get_sample(sample)
    barcode_file = samples[sample]["bc"]
    bcs[sample] = pd.read_csv(barcode_file, sep="\t", header=None)[0].values
#separates the samples into Naive and Treated
naive = []
for sample in samples:
    if sample.startswith("Naive"):
        naive.append(sample)
treated = []
for sample in samples:
    if sample not in naive:
        treated.append(sample)

#assign a clone to each cell based on its barcode UMI counts
def assign_clones(name):
    lineage = X[name][:, lin_idx].tocsr()
    #store the clone assigned to each cell
    clones = np.full(lineage.shape[0], None, dtype=object)
    for cell in range(lineage.shape[0]):
        start = lineage.indptr[cell]
        end = lineage.indptr[cell + 1]
        if start == end: # Skip cell if it has no barcode
            continue
        #UMI counts and their corresponding barcode positions
        umi_counts = lineage.data[start:end]
        barcode_positions = lineage.indices[start:end]
        #sort UMI counts from highest to lowest
        sorted_indices = np.argsort(umi_counts)[::-1]
        #highest UMI count
        top_umi = umi_counts[sorted_indices[0]]
        #second-highest UMI count (0 if there is only one barcode)
        second_umi = umi_counts[sorted_indices[1]] if len(umi_counts) > 1 else 0
        # 1. The highest UMI count must be at least 2
        # 2. The highest UMI count must be at least twice the second-highest UMI count
        if top_umi >= 2 and top_umi >= 2 * second_umi:
            #name of the top barcode to assign it to the cell
            top_barcode_position = barcode_positions[sorted_indices[0]]
            clones[cell] = lin_names[top_barcode_position]
    #clone assignments with cell barcodes as the index
    return pd.Series(clones, index=bcs[name])

# Assign clones for every sample
assign = {}
for sample in samples:
    assign[sample] = assign_clones(sample)
#how many naive cells belong to each clone
naive_counts_list = []
for sample in naive:
    naive_counts_list.append(assign[sample])
naive_counts = pd.concat(naive_counts_list)
counts = naive_counts.dropna().value_counts()
#keep clones that have at least MIN_CELLS cells - config.py
#also remove clones listed in EXCLUDE - config.py
clones = []
for clone in counts.index:
    if counts[clone] >= MIN_CELLS and clone not in EXCLUDE:
        clones.append(clone)
clones = np.array(clones)
#save number of naive cells for each selected clone
size = counts.loc[clones].values.astype(np.float32)
#get surviving cells for each clone in each treated sample
treated_counts = []
for sample in treated:
    sample_counts = assign[sample].value_counts()
    # Match the counts to the selected clones
    sample_counts = sample_counts.reindex(clones).fillna(0)
    treated_counts.append(sample_counts.values)
# Convert counts into an array
treated_clone_counts = np.stack(treated_counts, axis=1).astype(np.float32)
# Get the number of clones and treatments
n, treated_samples = treated_clone_counts.shape
print(
    f"Eligible clones: {n} | Treatments: {treated_samples} | "
    f"Size median: {np.median(size)} | Max: {size.max()}",
    flush=True
)

# ====================================================================================================

# 3. Prepare gene expression data

# gene expression matrices from all naive samples
naive_expression_matrices = []
for sample in naive:
    sample_gene_expression = X[sample][:, gene_idx]
    naive_expression_matrices.append(sample_gene_expression)
#combine gene expression matrices from all naive samples
naive_gene_expression = sp.vstack(naive_expression_matrices).tocsr()
# clone assignments from all naive samples
naive_clone_labels = []
for sample in naive:
    sample_clone_labels = assign[sample].values
    naive_clone_labels.extend(sample_clone_labels)
naive_clone_labels = np.array(naive_clone_labels)
#get cells belonging to the selected clones
selected_cell_mask = pd.Series(naive_clone_labels).isin(clones).values
#keep only cells belonging to the selected clones
naive_gene_expression = naive_gene_expression[selected_cell_mask]
naive_clone_labels = naive_clone_labels[selected_cell_mask]
#total gene expression counts for each cell
cell_library_sizes = np.asarray(naive_gene_expression.sum(axis=1)).flatten()
#scaling factors to normalize each cell to 10,000 counts
cell_scaling_factors = 1e4 / np.maximum(cell_library_sizes, 1)
# Apply normalization
naive_gene_expression = (sp.diags(cell_scaling_factors) @ naive_gene_expression).tocsr()
#log1p transformation to normalized gene expression values
naive_gene_expression.data = np.log1p(naive_gene_expression.data)

# ===================================================================================================

# 4. Perform PCA

#mean expression of each gene
mean = np.asarray(naive_gene_expression.mean(axis=0)).flatten()
#variance of each gene
var = np.asarray(naive_gene_expression.multiply(naive_gene_expression).mean(axis=0)).flatten() - mean**2
#genes with the highest variance
hvg = np.argsort(var)[::-1][:N_HVG]
#Standardize by clipping extreme values between -10 and 10
D = StandardScaler().fit_transform(naive_gene_expression[:, hvg].toarray())
D = np.clip(D, -10, 10)
#PCA to N_PCS components - config.py
pcs = PCA(N_PCS, random_state=0).fit_transform(D).astype(np.float32)
print("Cells used:", pcs.shape, flush=True)

# ========================================================================================

# 5. Generate clone-level features

#group cells by clone
rng = np.random.default_rng(0)
#each clone can have a maximum of MAXC cells - config.py
clone_cell_pcs = np.zeros((n, MAXC, N_PCS), dtype=np.float32)
# Create a mask to identify empty positions
# True means the position is empty
mask = np.ones((n, MAXC), dtype=bool)
for i, clone in enumerate(clones):
    #positions of cells belonging to this clone
    cell_indices = np.where(naive_clone_labels == clone)[0]
    #if there are more cells than MAXC, randomly select MAXC cells - config.py
    if len(cell_indices) > MAXC:
        cell_indices = rng.choice(cell_indices, MAXC, replace=False)
    # Store the PCA values for the selected cells
    clone_cell_pcs[i, :len(cell_indices)] = pcs[cell_indices]
    #mark the positions containing actual cells as filled
    mask[i, :len(cell_indices)] = False
valid = (~mask).astype(np.float32)
#average PCA values for each clone
mean_pc = (clone_cell_pcs * valid[..., None]).sum(axis=1) / valid.sum(axis=1, keepdims=True)
#log of the original clone sizes
logsize = np.log(size).astype(np.float32)
# mean gene expression for each clone
# Create an empty array to store mean gene expression for each clone
mean_gene_expression = np.zeros((n, naive_gene_expression.shape[1]), dtype=np.float32)
for i, clone in enumerate(clones):
    #all cells belonging to this clone
    cell_indices = np.where(naive_clone_labels == clone)[0]
    # average gene expression for these cells
    mean_gene_expression[i] = np.asarray(naive_gene_expression[cell_indices].mean(axis=0)).flatten()

# ==========================================================================================
# 6. Prepare data for modelling

# Split clones into 5 groups for cross-validation
# Shuffle the data and use a fixed random seed
folds = list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))
#convert log clone sizes into a PyTorch tensor
logs_all = torch.tensor(np.log(size), dtype=torch.float32)