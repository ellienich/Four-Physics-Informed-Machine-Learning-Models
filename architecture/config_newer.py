import os

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
TRAIN_PATH = "train_data.csv"
TEST_PATH = "test_data.csv"

MODEL_DIR = 'saved_models_new'
LOAD_VERSION = ' ' 
SAVE_PATH = os.path.join(MODEL_DIR, LOAD_VERSION)

RESULTS_DIR = os.path.join('results_new', LOAD_VERSION)
RESULTS_FILE = os.path.join('results_new', 'all_results')
predictions_dir = os.path.join(RESULTS_DIR, 'predictions')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(predictions_dir, exist_ok=True)
# ----------------------------------------------------------------
# Data columns
# Must match the CSV headers.
# Y_COLS and OUTPUT_KEYS share the same positional mapping.
# ----------------------------------------------------------------
X_COLS = [
    'comp_freq', 'T_w_in', 'T_b_in', 'T_w_out',
    'T_con_in', 'T_con_out', 'T_evap_out'
]

Y_COLS = [
    'p_low', 'p_diff',
    'h_evap_out', 'h_con_in', 'h_con_out',
    'vol_eff_calc', 'eff_is',
    'ref_mass_flow', 'P_elec'
]

OUTPUT_KEYS = [
    'P_low', 'P_diff',
    'h1', 'h2', 'h3',
    'eta_v', 'eta_is',
    'm_dot', 'power'
]

# Indexing
COMP_FREQ_IDX = X_COLS.index('comp_freq')
T_CON_IDX = X_COLS.index('T_con_out')
T_EVAP_IDX = X_COLS.index('T_evap_out')

# ----------------------------------------------------------------
# Architecture
# ----------------------------------------------------------------
PRESSURE_NET = {
    "hidden_layers": [64],
    "outputs": ["P_low", "P_diff"],
}

ENTHALPY_NET = {
    "hidden_layers": [64],
    "outputs": ["h1", "h2", "h3"],
}

MDOT_NET = {
    "hidden_layers": [64],
    "outputs": ["m_dot"],
}

POWER_NET = {
    "hidden_layers": [64],
    "outputs": ["power"],
}

ACTIVATION    = 'relu'
DROPOUT_RATE  = 0.1
L2            = 1e-4
SEED          = 42

# Set True to use alpha * m_dot * (h2-h1) physics shortcut in PowerHead
USE_PHYSICS_SHORTCUT = False

# ----------------------------------------------------------------
# Training
# ----------------------------------------------------------------
LEARNING_RATE  = 1e-4
LR_MIN         = 1e-5
WARMUP_EPOCHS  = 20
BATCH_SIZE     = 32
EPOCHS         = 1000
PATIENCE       = 20
MIN_DELTA      = 1e-6
EARLY_STOPPING = True

# ----------------------------------------------------------------
# Flags 
# ----------------------------------------------------------------
ACTIVE_MODULES = {
    "pressure": True,
    "enthalpy": True,
    "mdot": True,
    "power": True,

}

ACTIVE_CONSTRAINS = {
    "pressure": True,
    "enthalpy": True,
    "carnot_cop": True,
}
# ----------------------------------------------------------------
# Loss weights  (one per loss term)
# ----------------------------------------------------------------
LOSS_WEIGHTS = {
    'pressure':   2.0,
    'enthalpy':   1.0,
    'efficiency': 1.0,
    'mdot':   1.0,
    'power':      1.0,
    'physics':    0.1,   # soft penalty: P_high > P_low, h2 > h1, h2 > h3
}

PHYSICS_WEIGHTS = {
    'pressure':   1.0,
    'enthalpy':   1.0,
    'carnot_cop': 1.0,
}