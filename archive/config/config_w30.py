# ============================================
# Model configuration - single source of truth
# Change values here, not in the notebook
# ============================================

# Data
TIME_STEPS = 30
N_FEATURES = 23

# Model architecture
HIDDEN_SIZE = 32      # reduced from 64 to curb overfitting
N_LAYERS = 2
DROPOUT = 0.2         # was 0.0, now added dropout

# Training
BATCH_SIZE = 64
LR = 5e-4             # reduced from 1e-3 for stability with dropout
N_EPOCHS = 200
HUBER_DELTA = 1.0
GRAD_CLIP_NORM = 1.0
PATIENCE = 20

# Paths
DATA_DIR = '../../data/processed/train_val_test_w30'
SAVE_DIR = '../archive/models/w30'
