from torch.utils.data import DataLoader

from annotation import load_annotations
from config import NUM_TEST_CLIPS, TRAIN_EXCLUDED_FILENAME_LIST
from dataset import UCF101Dataset

def create_dataloaders(train_csv_path, test_csv_path, train_video_dir,
                       test_video_dir, clip_len: int, temporal_stride: int,
                       train_batch_size: int, num_workers: int = 2):
    train_df, val_df, test_df, class_to_idx = (
        load_annotations(train_csv_path, test_csv_path)
    )

    train_dataset = UCF101Dataset(
        train_df,
        video_dir=train_video_dir,
        training=True,
        clip_len=clip_len,
        temporal_stride=temporal_stride,
        excluded_filenames=TRAIN_EXCLUDED_FILENAME_LIST,
    )

    val_dataset = UCF101Dataset(
        val_df,
        video_dir=train_video_dir,
        training=False,
        clip_len=clip_len,
        temporal_stride=temporal_stride,
        num_test_clips=NUM_TEST_CLIPS,
        excluded_filenames=TRAIN_EXCLUDED_FILENAME_LIST,
    )

    test_dataset = UCF101Dataset(
        test_df,
        video_dir=test_video_dir,
        training=False,
        clip_len=clip_len,
        temporal_stride=temporal_stride,
        num_test_clips=NUM_TEST_CLIPS
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_to_idx
    )
