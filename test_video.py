import torch

from video import decode_video


if __name__ == "__main__":
    sample_video = decode_video("sample_videos/v_CricketShot_g01_c01.avi")
    assert isinstance(sample_video, torch.Tensor)
    print(sample_video.shape)
