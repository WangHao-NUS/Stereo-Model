from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class KittiStereoDataset(Dataset):
    """Minimal KITTI-style stereo dataset.

    Expected layout:

    data_root/
      training/
        image_2/  # left images
        image_3/  # right images
      meta/
        samples.txt
    """

    def __init__(self, data_root, split="training", image_size=None, samples_file=None):
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size

        if samples_file is None:
            samples_file = self.data_root / "meta" / "samples.txt"
        else:
            samples_file = Path(samples_file)

        if not samples_file.exists():
            raise FileNotFoundError(f"Samples file not found: {samples_file}")

        self.samples = [
            line.strip()
            for line in samples_file.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

        if not self.samples:
            raise ValueError(f"No samples found in: {samples_file}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        filename = self.samples[index]
        left_path = self.data_root / self.split / "image_2" / filename
        right_path = self.data_root / self.split / "image_3" / filename

        left = self._load_rgb_tensor(left_path)
        right = self._load_rgb_tensor(right_path)

        return {
            "left": left,
            "right": right,
            "filename": filename,
            "left_path": str(left_path),
            "right_path": str(right_path),
        }

    def _load_rgb_tensor(self, path):
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        image = Image.open(path).convert("RGB")
        if self.image_size is not None:
            height, width = self.image_size
            image = image.resize((width, height), Image.BILINEAR)

        tensor = torch.as_tensor(list(image.getdata()), dtype=torch.float32)
        tensor = tensor.view(image.height, image.width, 3).permute(2, 0, 1)
        return tensor / 255.0

