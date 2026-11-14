import os
import json
import itertools
import random
import numpy as np
import torch
from torch.utils.data import Dataset

# All 15 non-empty combinations of [T1, T1ce, T2, FLAIR]
ALL_SUBSETS = [
    list(mask) for mask in itertools.product([0, 1], repeat=4) if sum(mask) > 0
]


def mask_to_name(mask: list[int]) -> str:
    names = ["T1", "T1ce", "T2", "FLAIR"]
    return "+".join(n for n, m in zip(names, mask) if m == 1)


class BraTS23MissingModalityDataset(Dataset):
    def __init__(
        self,
        proc_dir: str = r"C:\USER2\datasets\BraTS2023_proc",
        split: str = "train",
        patch_size: tuple[int, int, int] = (96, 96, 96),
        fixed_mask: list[int] | None = None,
    ):
        self.proc_dir = proc_dir
        self.split = split
        self.patch_size = patch_size
        self.fixed_mask = fixed_mask

        with open(os.path.join(proc_dir, "splits.json"), "r") as f:
            self.case_ids = json.load(f)[split]

    def __len__(self) -> int:
        return len(self.case_ids)

    def _random_crop(self, img: np.ndarray, seg: np.ndarray):
        _, D, H, W = img.shape
        pd, ph, pw = self.patch_size

        if random.random() < 0.75 and np.any(seg > 0):
            fg = np.argwhere(seg > 0)
            cz, cy, cx = fg[random.randint(0, len(fg) - 1)]
            z0 = int(np.clip(cz - pd // 2 + random.randint(-12, 12), 0, D - pd))
            y0 = int(np.clip(cy - ph // 2 + random.randint(-12, 12), 0, H - ph))
            x0 = int(np.clip(cx - pw // 2 + random.randint(-12, 12), 0, W - pw))
        else:
            z0 = random.randint(0, D - pd)
            y0 = random.randint(0, H - ph)
            x0 = random.randint(0, W - pw)

        return (
            img[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw],
            seg[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw],
        )

    def __getitem__(self, idx: int):
        cid = self.case_ids[idx]
        data = np.load(os.path.join(self.proc_dir, f"{cid}.npz"))
        img = data["image"].astype(np.float32)
        seg = data["label"].astype(np.int64)

        if self.split == "train":
            img, seg = self._random_crop(img, seg)
            for axis in (1, 2, 3):
                if random.random() < 0.5:
                    img = np.flip(img, axis=axis)
                    seg = np.flip(seg, axis=axis - 1)
            img = np.ascontiguousarray(img)
            seg = np.ascontiguousarray(seg)
            v_list = self.fixed_mask if self.fixed_mask is not None else random.choice(ALL_SUBSETS)
        else:
            v_list = self.fixed_mask if self.fixed_mask is not None else [1, 1, 1, 1]

        v = torch.tensor(v_list, dtype=torch.float32)
        return {
            "image": torch.from_numpy(img) * v[:, None, None, None],
            "label": torch.from_numpy(seg),
            "v": v,
            "case_id": cid,
        }