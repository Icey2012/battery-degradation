# ============================================
# Model configuration - w150 experiment
# TIME_STEPS=150, STRIDE=10
# ============================================

# Data
TIME_STEPS = 150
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
DATA_DIR = '../../data/processed/train_val_test_w150'
SAVE_DIR = '../archive/models/w150'
