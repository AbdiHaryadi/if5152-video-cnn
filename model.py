import torch.nn as nn
from torchvision.models.video import (
    r2plus1d_18,
    R2Plus1D_18_Weights,
    mc3_18,
    MC3_18_Weights,
    r3d_18,
    R3D_18_Weights
)


MODEL_CONFIGS = {
    "r2plus1d_18": (
        r2plus1d_18,
        R2Plus1D_18_Weights.KINETICS400_V1
    ),

    "mc3_18": (
        mc3_18,
        MC3_18_Weights.KINETICS400_V1
    ),

    "r3d_18": (
        r3d_18,
        R3D_18_Weights.KINETICS400_V1
    )
}


def create_model(model_name, num_classes):
    constructor, weights = MODEL_CONFIGS[model_name]

    model = constructor(weights=weights)

    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    return model
