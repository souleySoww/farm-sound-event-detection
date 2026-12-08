# src/config.py
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
EXTERNAL_DIR = ROOT / "data_external"
SYNTH_DIR = ROOT / "data_synth"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

# Classes
ANIMALS = ["dog", "cat", "sheep", "cow", "rooster"]
BACKGROUND = "others"
ALL_FOLDERS = ANIMALS + [BACKGROUND]

# Audio
SR = 22050  # sample rate used everywhere in the project

# Silence trimming (used to find the real active part of ESC-50 clips)
TOP_DB = 35
FRAME_LENGTH = 1024
HOP_LENGTH = 256

# ESC-50 target id -> name (file name format: fold-sourceID-take-target.wav)
ESC50_TARGETS = {
    0: "dog", 1: "rooster", 2: "pig", 3: "cow", 4: "frog", 5: "cat",
    6: "hen", 7: "insects", 8: "sheep", 9: "crow", 10: "rain",
    11: "sea_waves", 12: "crackling_fire", 13: "crickets",
    14: "chirping_birds", 15: "water_drops", 16: "wind",
    17: "pouring_water", 18: "toilet_flush", 19: "thunderstorm",
    20: "crying_baby", 21: "sneezing", 22: "clapping", 23: "breathing",
    24: "coughing", 25: "footsteps", 26: "laughing", 27: "brushing_teeth",
    28: "snoring", 29: "drinking_sipping", 30: "door_wood_knock",
    31: "mouse_click", 32: "keyboard_typing", 33: "door_wood_creaks",
    34: "can_opening", 35: "washing_machine", 36: "vacuum_cleaner",
    37: "clock_alarm", 38: "clock_tick", 39: "glass_breaking",
    40: "helicopter", 41: "chainsaw", 42: "siren", 43: "car_horn",
    44: "engine", 45: "train", 46: "church_bells", 47: "airplane",
    48: "fireworks", 49: "hand_saw",
}

# Segmentation (hysteresis on high-passed RMS energy)
HP_CUTOFF_HZ = 200     # remove low-frequency rumble before measuring energy
SMOOTH_FRAMES = 5      # median filter length on the dB envelope
FLOOR_PCT = 5          # percentile used as noise floor estimate
HIGH_DB = 12.0         # an event must reach floor + HIGH_DB somewhere
LOW_DB = 6.0           # boundaries extend down to floor + LOW_DB
MIN_EVENT_S = 0.15     # drop blobs shorter than this
MERGE_GAP_S = 0.30     # merge blobs separated by less than this
SNAP_END_S = 0.6       # snap event end to trailing zero padding if closer than this

# Review flags
MAX_ACTIVE_FRAC = 0.85  # active share of the non-padded clip
MAX_EVENT_S = 3.0       # a single event longer than this is suspicious
MIN_CONTRAST_DB = 12.0  # p95 - floor; below this the clip is too flat

# Annotations (versioned in git) and split
ANNOT_DIR = ROOT / "annotations"
SPLIT_RATIOS = (0.70, 0.15, 0.15)   # train / val / test
SEED = 42

# Splits
SPLITS = ("train", "val", "test")

# Synthetic scenes
SCENE_DUR_S = 60.0
LABEL_HOP_S = 0.02              # frame resolution of ground-truth label matrices
EVENTS_PER_SCENE = (4, 12)      # min / max number of animal events per scene
P_EMPTY_SCENE = 0.10            # scenes with background only ("say nothing")
OVERLAP_PROBS = (0.2, 0.6)      # per-scene chance an event is stacked on another
MIN_SAME_CLASS_GAP_S = 0.6      # same-class events never touch (would merge into one)
MAX_CONCURRENT = 3              # max animals vocalizing at once
BG_DB_RANGE = (-40.0, -25.0)    # background RMS level (dBFS)
SNR_RANGE_DB = (3.0, 20.0)      # event RMS above background RMS
MAX_EVENT_RMS_DB = -12.0        # cap on event loudness (avoids clipping)
FADE_S = 0.01                   # fade in/out on each event (avoids clicks)
BG_XFADE_S = 0.25               # crossfade between concatenated background clips
PINK_REL_DB = -10.0             # pink noise level relative to the background clips
BG_OTHERS_GAIN_DB = (-25.0, 0.0)  # level of 'others' clips vs pink noise floor (per scene)

# Classic features
N_FFT = 1024
N_MFCC = 20
CONTEXT_S = 0.5         # window for context mean/std features
TRAIN_STRIDE = 3        # keep every 3rd frame for training (frames are highly correlated)

# Post-processing / event evaluation
POST_PATH = MODELS_DIR / "postprocess.json"
EVAL_COLLAR_S = 0.5     # tolerance on onset and offset (project rule)
LOW_RATIO = 0.6         # hysteresis: events extend down to LOW_RATIO * threshold

# Deep learning
N_MELS = 64
DL_PATH = MODELS_DIR / "dl.pt"
DL_EPOCHS = 40
DL_PATIENCE = 8         # early stopping on val frame F1
DL_BATCH = 16
DL_CROP_S = 10.0
DL_CROPS_PER_SCENE = 6  # random crops drawn per scene and per epoch
DL_LR = 1e-3
