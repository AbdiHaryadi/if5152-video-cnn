import torch
from torch.utils.data import Dataset

from preprocess import spatial_transform
from video import decode_video, random_temporal_clip, uniform_temporal_clips

class UCF101Dataset(Dataset):
    def __init__(
        self,
        dataframe,
        video_dir,
        training=False,
        clip_len=16,
        temporal_stride=2,
        num_test_clips=10,
        excluded_filenames=None,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.video_dir = video_dir
        self.training = training
        self.clip_len = clip_len
        self.temporal_stride = temporal_stride
        self.num_test_clips = num_test_clips

        if excluded_filenames is not None:
            self.df = self.df[~self.df["video_name"].isin(excluded_filenames)]
            self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        video_path = self.video_dir / row["video_name"]

        try:
            video = decode_video(video_path)
        except:
            raise ValueError(f"Cannot read {video_path}")

        label = int(row["label"])

        if self.training:
            frames = random_temporal_clip(
                video,
                self.clip_len,
                self.temporal_stride
            )

            frames = spatial_transform(
                frames,
                training=True
            )

            return frames, label

        else:
            clips = uniform_temporal_clips(
                video,
                self.clip_len,
                self.temporal_stride,
                self.num_test_clips
            )

            clips = torch.stack([
                spatial_transform(
                    clip,
                    training=False
                )
                for clip in clips
            ])

            # N, C, T, H, W
            return clips, label
