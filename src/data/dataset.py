from datasets import load_dataset

CACHE_DIR = "data/hf_cache"


def load_cub():
    """Load CUB-200-2011 train/test splits from Hugging Face."""
    train = load_dataset("Multimodal-Fatima/CUB_train", split="train", cache_dir=CACHE_DIR)
    test = load_dataset("Multimodal-Fatima/CUB_test", split="test", cache_dir=CACHE_DIR)
    return train, test


def get_class_names(ds):
    """Return the list of 200 species names (works for ClassLabel or plain strings)."""
    feat = ds.features["label"]
    if hasattr(feat, "names"):
        return feat.names
    return sorted(set(ds["label"]))


def split_captions(description):
    """The description column holds 10 captions separated by newlines."""
    return [c.strip() for c in description.split("\n") if c.strip()]

from torch.utils.data import Dataset


class CubClassificationDataset(Dataset):
    def __init__(self, hf_ds, indices, class_names, transform=None):
        self.ds = hf_ds
        self.indices = list(indices)
        self.name_to_id = {n: i for i, n in enumerate(class_names)}
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        item = self.ds[self.indices[i]]
        img = item["image"].convert("RGB")  # fixes the 8 grayscale images
        label = item["label"]
        if isinstance(label, str):
            label = self.name_to_id[label]
        if self.transform:
            img = self.transform(img)
        return img, label

class CubImageDataset(Dataset):
    """Images only (colorization). The transform must NOT normalize: the
    trainer converts the [0, 1] RGB tensor to Lab itself."""

    def __init__(self, hf_ds, indices, transform):
        self.ds = hf_ds
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.transform(self.ds[self.indices[i]]["image"].convert("RGB"))


class CubCaptionDataset(Dataset):
    """Image + all of its cleaned captions as token-id lists (captioning).

    Returning every caption lets the trainer run the frozen encoder once per
    image and reuse its features for all ~10 captions.
    """

    def __init__(self, hf_ds, indices, transform, vocab, max_len=40):
        from src.data.captions import captions_for

        self.ds = hf_ds
        self.indices = list(indices)
        self.transform = transform
        self.vocab = vocab
        self.captions = [captions_for(d) for d in hf_ds.select(self.indices)["description"]]
        self.max_len = max_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img = self.transform(self.ds[self.indices[i]]["image"].convert("RGB"))
        ids = [self.vocab.encode(c, self.max_len) for c in self.captions[i]]
        return img, ids, i
