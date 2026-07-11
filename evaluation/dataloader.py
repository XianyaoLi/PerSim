import json
import torch
from torch.utils.data import Dataset


COOC_RADIUS = 2.5  # meters, same-room co-occurrence radius


class PerSimDataset(Dataset):
    def __init__(self, samples, vocab):
        self.samples = samples
        self.vocab = vocab

        self.movable_to_idx = {c: i for i, c in enumerate(vocab["movable_categories"])}
        self.room_to_idx = {r: i for i, r in enumerate(vocab["rooms"])}

        self.num_movable = len(vocab["movable_categories"])
        self.num_rooms = len(vocab["rooms"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        object_cat_idx = self.movable_to_idx.get(s["object_category"], 0)
        persona_vec = torch.tensor(s["persona_vector"], dtype=torch.float32)
        time_hour = max(s.get("time_hour", 0), 0)
        is_weekend = s.get("is_weekend", 0)
        target_room_idx = self.room_to_idx.get(s.get("target_room", ""), 0)

        cooc_label = torch.zeros(self.num_movable, dtype=torch.float32)
        target_room = s.get("target_room", "")
        for nb in s.get("neighbors", []):
            if nb.get("type") != "movable":
                continue
            if nb.get("room") != target_room or not target_room:
                continue
            if nb.get("distance", 999) > COOC_RADIUS:
                continue
            ci = self.movable_to_idx.get(nb["category"])
            if ci is not None:
                cooc_label[ci] = 1.0

        return {
            "object_cat_idx": object_cat_idx,
            "persona_vec": persona_vec,
            "time_hour": time_hour,
            "is_weekend": is_weekend,
            "target_room_idx": target_room_idx,
            "cooc_label": cooc_label,
        }


def load_and_split(data_path, vocab_path):
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
    with open(data_path, "r") as f:
        all_samples = json.load(f)

    train, val, test = [], [], []
    for s in all_samples:
        d = s.get("day", 1)
        if d <= 10:
            train.append(s)
        elif d <= 12:
            val.append(s)
        else:
            test.append(s)

    return (
        PerSimDataset(train, vocab),
        PerSimDataset(val, vocab),
        PerSimDataset(test, vocab),
        vocab,
    )
