import numpy as np
import pytest
import torch

from swiftspad import SPADSimulator, build_dataset
from swiftspad.data import MovingCropsDataset, NpySequenceDataset, VideoFolderDataset
from swiftspad.data.augment import augment_sequence, cv2


def check_sample(sample, frames, height, width):
    assert sample["spad"].shape == (frames, height, width)
    assert sample["spad"].dtype == torch.float32
    assert sample["gt"].shape == (1, height, width)
    assert 0.0 <= float(sample["gt"].min()) and float(sample["gt"].max()) <= 1.0
    assert isinstance(sample["name"], str)


def test_moving_crops(toy_root):
    train = MovingCropsDataset(toy_root / "images", split="train", num_frames=12, crop_size=48)
    sample = train[0]
    check_sample(sample, 12, 48, 48)
    assert set(torch.unique(sample["spad"]).tolist()) <= {0.0, 1.0}
    test = MovingCropsDataset(toy_root / "images", split="test", num_frames=12, crop_size=48)
    assert len(test) == 8 and not test.augment and test.deterministic
    assert torch.equal(test[1]["spad"], test[1]["spad"])  # same noise and motion on every pass


@pytest.mark.parametrize("motion", ["linear", "nonlinear", "mixed"])
def test_trajectories_are_anchored_at_the_centre_frame(toy_root, motion):
    ds = MovingCropsDataset(toy_root / "images", num_frames=24, crop_size=32, motion=motion)
    rng = np.random.default_rng(0)
    for _ in range(5):
        offsets = ds.trajectory(rng)
        assert offsets.shape == (24, 2)
        assert np.allclose(offsets[12], 0.0)


def test_nonlinear_motion_is_not_linear(toy_root):
    ds = MovingCropsDataset(toy_root / "images", num_frames=24, crop_size=32, motion="nonlinear")
    offsets = ds.trajectory(np.random.default_rng(1))
    second_difference = np.diff(offsets, n=2, axis=0)
    assert np.abs(second_difference).max() > 1e-6


def test_simulated_frames_follow_the_target(toy_root):
    # Without motion, the frame average estimates the detection probability of the target.
    ds = MovingCropsDataset(toy_root / "images", split="test", num_frames=400, crop_size=32, max_velocity=0.0)
    sample = ds[0]
    expected = ds.simulator.detection_probability(sample["gt"][0].numpy())
    assert np.abs(sample["spad"].mean(0).numpy() - expected).mean() < 0.03


def test_npy_sequences(toy_root):
    train = NpySequenceDataset(toy_root / "npy", split="train", num_frames=24, crop_size=48)
    check_sample(train[0], 24, 48, 48)
    test = NpySequenceDataset(toy_root / "npy", split="test", num_frames=24, crop_size=64)
    check_sample(test[0], 24, 64, 64)
    assert torch.equal(test[0]["spad"], test[0]["spad"])


def test_video_folder_with_frame_folders(toy_root):
    train = VideoFolderDataset(toy_root / "videos", split="train", num_frames=16, crop_size=[40, 56])
    assert len(train) == 6
    check_sample(train[0], 16, 40, 56)
    test = VideoFolderDataset(toy_root / "videos", split="test", num_frames=16, crop_size=48, num_spad_average=4)
    sample = test[0]
    check_sample(sample, 16, 48, 48)
    assert set(torch.unique(sample["spad"]).tolist()) <= {0.0, 0.25, 0.5, 0.75, 1.0}


def test_short_clips_are_padded(toy_root):
    ds = VideoFolderDataset(toy_root / "videos", split="test", num_frames=40, crop_size=32)  # clips have 32 frames
    check_sample(ds[0], 40, 32, 32)


@pytest.mark.skipif(cv2 is None, reason="OpenCV not installed")
def test_video_files(tmp_path):
    folder = tmp_path / "clips"
    folder.mkdir()
    writer = cv2.VideoWriter(str(folder / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    if not writer.isOpened():
        pytest.skip("no mp4 encoder available")
    rng = np.random.default_rng(0)
    for _ in range(30):
        writer.write(rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8))
    writer.release()
    ds = VideoFolderDataset(folder, split="test", num_frames=24, crop_size=32)
    check_sample(ds[0], 24, 32, 32)


def test_build_dataset_fills_in_frames_and_split(toy_root):
    ds = build_dataset({"name": "imnet", "root": str(toy_root / "images"), "crop_size": 32}, num_frames=10, split="test")
    assert isinstance(ds, MovingCropsDataset) and ds.num_frames == 10 and len(ds) == 8


def test_augment_sequence_handles_rectangles_and_small_frames():
    rng = np.random.default_rng(0)
    frames = [np.full((30, 50), i, dtype=np.uint8) for i in range(4)]
    for _ in range(10):
        out = augment_sequence(frames, (40, 24), augment=True, rng=rng)
        assert all(f.shape == (40, 24) for f in out)
        assert [int(f[0, 0]) for f in out] == [0, 1, 2, 3]
    centred = augment_sequence(frames, (20, 20), augment=False, rng=rng)
    assert all(f.shape == (20, 20) for f in centred)


def test_simulator_parameters_reach_the_dataset(toy_root):
    ds = MovingCropsDataset(toy_root / "images", num_frames=4, crop_size=32, q=0.9, dcr=50.0)
    assert isinstance(ds.simulator, SPADSimulator) and ds.simulator.q == 0.9 and ds.simulator.dcr == 50.0
