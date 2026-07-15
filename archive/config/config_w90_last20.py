# ============================================
# Model configuration - w90 experiment
# TIME_STEPS=90, STRIDE=2
# ============================================

# Data
TIME_STEPS = 90
N_FEATURES = 23

# Model architecture
HIDDEN_SIZE = 32
N_LAYERS = 2
DROPOUT = 0.2

# Training
BATCH_SIZE = 64
LR = 5e-4
N_EPOCHS = 200
HUBER_DELTA = 1.0
GRAD_CLIP_NORM = 1.0
PATIENCE = 20

# Paths
DATA_DIR = '../../data/processed/train_val_test_w90_last20'
SAVE_DIR = '../archive/models/w90_last20'
