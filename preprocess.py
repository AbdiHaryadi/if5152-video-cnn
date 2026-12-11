import random

from config import CROP_SIZE, RESIZE_SIZE
import torch
import torch.nn.functional as F

MEAN = torch.tensor(
    [0.43216, 0.394666, 0.37645]
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.22803, 0.22145, 0.216989]
).view(1, 3, 1, 1)


def spatial_transform(
    frames,
    training=False
):
    """
    Input:
        (T, C, H, W), uint8

    Output:
        (C, T, 112, 112), float32
    """

    frames = frames.float() / 255.0

    # Resize all frames consistently.
    frames = F.interpolate(
        frames,
        size=RESIZE_SIZE,
        mode="bilinear",
        align_corners=False
    )

    _, _, height, width = frames.shape

    crop_h, crop_w = CROP_SIZE

    if training:
        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
    else:
        top = (height - crop_h) // 2
        left = (width - crop_w) // 2

    frames = frames[
        :,
        :,
        top:top + crop_h,
        left:left + crop_w
    ]

    if training and random.random() < 0.5:
        frames = torch.flip(frames, dims=[3])

    frames = (
        frames - MEAN
    ) / STD

    # T, C, H, W -> C, T, H, W
    frames = frames.permute(1, 0, 2, 3)

    return frames.contiguous()
