import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import KittiStereoDataset


def main():
    dataset = KittiStereoDataset(
        data_root="data/mini_kitti",
        image_size=(128, 416),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    print(f"num_samples: {len(dataset)}")
    print(f"filename: {batch['filename'][0]}")
    print(f"left shape: {tuple(batch['left'].shape)}")
    print(f"right shape: {tuple(batch['right'].shape)}")
    print(f"left range: {batch['left'].min().item():.4f} to {batch['left'].max().item():.4f}")
    print(f"right range: {batch['right'].min().item():.4f} to {batch['right'].max().item():.4f}")


if __name__ == "__main__":
    main()
