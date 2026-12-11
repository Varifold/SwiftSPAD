"""Create small synthetic datasets for trying the library without real data.

    python examples/make_toy_data.py data/toy

writes data/toy/images (moving_crops layout), data/toy/videos (video_folder layout, frame folders) and
data/toy/npy (npy_sequences layout).
"""
import argparse

from swiftspad.data.toy import make_toy_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default="data/toy")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = make_toy_data(args.root, seed=args.seed)
    print(f"toy data written to {root}")
