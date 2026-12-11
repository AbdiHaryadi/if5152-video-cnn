import random

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder
from tqdm import tqdm

def decode_video(video_path):
    """
    Decode an AVI video.

    Returns:
        Tensor of shape (T, C, H, W), uint8.
    """
    decoder = VideoDecoder(str(video_path))
    video = decoder[:]

    if video.shape[0] == 0:
        raise RuntimeError(f"Empty video: {video_path}")

    return video


def sample_frames(video, start, clip_len, temporal_stride):
    """
    Sample frames using a configurable temporal stride.

    Short videos are padded by repeating the final frame.
    """
    indices = (
        start
        + torch.arange(clip_len) * temporal_stride
    )

    indices = indices.clamp(max=video.shape[0] - 1)

    return video[indices]


def random_temporal_clip(video, clip_len, temporal_stride):
    span = (clip_len - 1) * temporal_stride + 1

    max_start = max(0, video.shape[0] - span)

    start = random.randint(0, max_start)

    return sample_frames(
        video, start, clip_len, temporal_stride
    )


def uniform_temporal_clips(
    video,
    clip_len,
    temporal_stride,
    num_clips=10
):
    """
    Uniformly sample temporal clips from a video.

    Returns:
        Tensor of shape (N, T, C, H, W).
    """
    span = (clip_len - 1) * temporal_stride + 1

    max_start = max(0, video.shape[0] - span)

    starts = np.linspace(
        0,
        max_start,
        num_clips
    ).round().astype(int)

    clips = [
        sample_frames(
            video,
            int(start),
            clip_len,
            temporal_stride
        )
        for start in starts
    ]

    return torch.stack(clips)


def detect_undetected_videos(video_dir):
    video_path_list = []
    undecoded_video_filename_list = []
    for video_path in (video_dir).iterdir():
        if video_path.name.startswith("v") and video_path.name.endswith(".avi"):
            video_path_list.append(video_path)

    for video_path in tqdm(video_path_list):
        try:
            decode_video(video_path)
        except Exception as e:
            print(f"{video_path.name}:", e)
            undecoded_video_filename_list.append(video_path.name)

    return undecoded_video_filename_list
