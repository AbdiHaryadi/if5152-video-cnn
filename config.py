import torch

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Dataset
NUM_CLASSES = 5
VAL_RATIO = 0.15

# Video sampling
NUM_TEST_CLIPS = 10

# Spatial processing
RESIZE_SIZE = (128, 171)
CROP_SIZE = (112, 112)

TRAIN_EXCLUDED_FILENAME_LIST = [
    'v_ShavingBeard_g22_c01.avi',
    'v_ShavingBeard_g22_c02.avi',
    'v_ShavingBeard_g22_c04.avi',
    'v_ShavingBeard_g22_c03.avi',
    'v_ShavingBeard_g22_c05.avi',
    'v_ShavingBeard_g22_c07.avi',
    'v_ShavingBeard_g22_c06.avi',
    'v_ShavingBeard_g09_c01.avi',
    'v_ShavingBeard_g09_c02.avi',
    'v_ShavingBeard_g09_c03.avi',
    'v_ShavingBeard_g09_c04.avi',
    'v_ShavingBeard_g09_c06.avi',
    'v_ShavingBeard_g09_c05.avi',
    'v_ShavingBeard_g09_c07.avi',
    'v_ShavingBeard_g10_c01.avi',
    'v_ShavingBeard_g10_c02.avi',
    'v_ShavingBeard_g10_c03.avi',
    'v_ShavingBeard_g10_c04.avi',
    'v_ShavingBeard_g10_c05.avi',
    'v_ShavingBeard_g10_c06.avi',
    'v_ShavingBeard_g10_c07.avi',
    'v_ShavingBeard_g24_c02.avi',
    'v_ShavingBeard_g24_c01.avi',
    'v_ShavingBeard_g24_c03.avi',
    'v_ShavingBeard_g24_c04.avi',
    'v_ShavingBeard_g24_c05.avi',
    'v_ShavingBeard_g24_c07.avi',
    'v_ShavingBeard_g24_c06.avi',
    'v_PlayingGuitar_g19_c05.avi',
]
