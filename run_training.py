import random

import numpy as np
from config import DEVICE, NUM_CLASSES, SEED
import torch
from torch import nn, optim

from dataloader import create_dataloaders
from model import create_model
from evaluate_model import evaluate
from train_model import train_one_epoch

# Training
LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def run_training(train_csv_path, test_csv_path, train_video_dir,
                 test_video_dir, model_name, best_model_path, *,
                 clip_len: int = 16, temporal_stride: int = 2,
                 num_epochs: int = 15, train_batch_size: int = 4,
                 eval_clip_batch_size: int = 4, num_workers: int = 2):
    set_seed(SEED)
    (
        train_loader,
        val_loader,
        test_loader,
        class_to_idx
    ) = create_dataloaders(
        train_csv_path,
        test_csv_path,
        train_video_dir,
        test_video_dir,
        clip_len=clip_len,
        temporal_stride=temporal_stride,
        train_batch_size=train_batch_size,
        num_workers=num_workers,
    )

    print("Classes:", class_to_idx)
    print("Device:", DEVICE)

    model = create_model(
        model_name,
        NUM_CLASSES
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=4,
        gamma=0.1
    )

    best_accuracy = -1.0

    for epoch in range(num_epochs):

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {epoch + 1}/{num_epochs} "
            f"| LR: {current_lr:.7f}"
        )

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE
        )

        val_metrics = evaluate(
            model,
            val_loader,
            torch.device(DEVICE),
            eval_clip_batch_size
        )

        scheduler.step()

        print(
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"| Train Acc: {train_metrics['accuracy']:.2f}%"
        )

        print(
            f"Val Video Acc: "
            f"{val_metrics['video_accuracy']:.2f}%"
        )

        if val_metrics["video_accuracy"] > best_accuracy:

            best_accuracy = val_metrics["video_accuracy"]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "accuracy": best_accuracy,
                    "class_to_idx": class_to_idx,
                },
                best_model_path
            )

            print("Saved best model.")

    # Load the best validation checkpoint.
    checkpoint = torch.load(
        best_model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nFinal testing...")

    test_metrics = evaluate(
        model,
        test_loader,
        torch.device(DEVICE),
        eval_clip_batch_size
    )

    print(
        f"Test Video Accuracy: "
        f"{test_metrics['video_accuracy']:.2f}%"
    )

    print(
        f"Test FPS: "
        f"{test_metrics['videos_per_second']:.3f} videos/s"
    )

    print(
        f"Test Time: "
        f"{test_metrics['elapsed_seconds']:.2f} seconds"
    )

    return model, test_metrics
