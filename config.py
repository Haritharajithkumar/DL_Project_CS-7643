# configurations for the models
MIN_CELLS = 3  # keep only clones with at least 3 naive cells
EXCLUDE = ["Lin266331"]  # drop the jackpot clone Lin266331
N_PCS = 30  # number of PCs per cell after PCA
N_HVG = 2000  # number of most variable genes used before PCA
MAXC = 64  # max cells used per clone in the attention model

# ridge
RIDGE_ALPHA = 200  # Ridge strength, higher means stronger penalty

# attention model
RANK_W = 4.0  # weight for rank loss, how much ranking matters
LR = 0.002  # learning rate, step size for training
WIDTH = 32  # hidden size of the attention model
DROPOUT = 0.3  # fraction dropped during training to avoid overfitting
N_SEEDS = 5  # number of runs averaged, each with a different seed
EPOCHS = 100  # max epochs, training can stop early if it stops improving
