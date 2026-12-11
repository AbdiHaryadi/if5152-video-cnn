import torch
from tqdm import tqdm

from config import CROP_SIZE, NUM_TEST_CLIPS

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    clip_batch_size=4
):
    model.eval()

    total_correct = 0
    total_videos = 0

    # I have no idea what's the usage for this. (Abdi)
    inference_start = torch.cuda.Event(
        enable_timing=True
    ) if device.type == "cuda" else None

    inference_end = torch.cuda.Event(
        enable_timing=True
    ) if device.type == "cuda" else None

    import time

    start_time = time.perf_counter()

    for clips, labels in tqdm(
        loader,
        desc="Evaluating"
    ):
        # B, N, C, T, H, W
        batch_size, num_clips = clips.shape[:2]

        clips = clips.to(
            device,
            non_blocking=True
        )

        # Process clips in smaller batches.
        clip_logits = []

        for start in range(
            0,
            num_clips,
            clip_batch_size
        ):
            end = min(
                start + clip_batch_size,
                num_clips
            )

            current_clips = clips[:, start:end]

            current_clips = current_clips.reshape(
                -1,
                *current_clips.shape[2:]
            )

            logits = model(current_clips)

            clip_logits.append(
                logits.softmax(dim=1)
            )

        # B, N, num_classes
        probabilities = torch.cat(
            clip_logits,
            dim=0
        ).reshape(
            batch_size,
            num_clips,
            -1
        )

        # Average temporal clip predictions.
        video_probabilities = probabilities.mean(
            dim=1
        )

        predictions = video_probabilities.argmax(
            dim=1
        )

        labels = labels.to(device)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_videos += batch_size

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    accuracy = (
        100.0 * total_correct / total_videos
    )

    fps = total_videos / elapsed

    return {
        "video_accuracy": accuracy,
        "videos_per_second": fps,
        "elapsed_seconds": elapsed
    }

from fvcore.nn import FlopCountAnalysis


def calculate_gflops(model, device, clip_len: int):
    model.eval()

    dummy_input = torch.randn(
        1,
        3,
        clip_len,
        CROP_SIZE[0],
        CROP_SIZE[1],
        device=device
    )

    with torch.no_grad():
        flops = FlopCountAnalysis(
            model,
            dummy_input
        ).total()

    gflops_per_clip = flops / 1e9

    gflops_per_video = (
        gflops_per_clip * NUM_TEST_CLIPS
    )

    return {
        "GFLOPs/clip": gflops_per_clip,
        "GFLOPs/video": gflops_per_video
    }

