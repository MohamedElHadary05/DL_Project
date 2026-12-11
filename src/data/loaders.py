# train / val / test DataLoaders for every task
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CubClassificationDataset, get_class_names, load_cub
from src.data.preprocessing import SEED, clean_test_indices, stratified_split
from src.data.transforms import get_eval_transform, get_train_transform


def split_indices(train_hf, test_hf, val_size=0.2, seed=SEED):
    """{'train', 'val', 'test'} -> indices. Same split for all three tasks, so the
    encoder never saw the val/test images of the colorization or caption runs."""
    train_idx, val_idx = stratified_split(train_hf["label"], val_size, seed)
    return {"train": train_idx, "val": val_idx, "test": clean_test_indices(len(test_hf))}


def make_loaders(datasets, batch_size, num_workers=2, drop_last_train=False):
    """One DataLoader per split; only 'train' is shuffled."""
    return {
        name: DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                         num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                         persistent_workers=num_workers > 0,
                         drop_last=drop_last_train and name == "train")
        for name, ds in datasets.items()
    }


def build_classification_loaders(image_size=128, batch_size=64, num_workers=2,
                                 val_size=0.2, seed=SEED, augmentation="light"):
    """Return (train_loader, val_loader, test_loader, class_names).

    Val is a stratified slice of the official train split (no augmentation);
    test is the official test split minus the leaked near-duplicate.
    """
    train_hf, test_hf = load_cub()
    class_names = get_class_names(train_hf)
    idx = split_indices(train_hf, test_hf, val_size, seed)
    eval_tf = get_eval_transform(image_size)

    datasets = {
        "train": CubClassificationDataset(train_hf, idx["train"], class_names,
                                          get_train_transform(image_size, augmentation)),
        "val": CubClassificationDataset(train_hf, idx["val"], class_names, eval_tf),
        "test": CubClassificationDataset(test_hf, idx["test"], class_names, eval_tf),
    }
    # MixUp/CutMix need equal-size batches, so the last partial batch is dropped.
    loaders = make_loaders(datasets, batch_size, num_workers, drop_last_train=True)
    return loaders["train"], loaders["val"], loaders["test"], class_names


def _color_transforms(size):
    from torchvision import transforms as T

    train = T.Compose([T.RandomResizedCrop(size, scale=(0.5, 1.0), antialias=True),
                       T.RandomHorizontalFlip(), T.ToTensor()])
    evaluate = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()])
    return train, evaluate


def build_colorization_loaders(image_size=224, batch_size=32, num_workers=2, seed=SEED):
    """{'train', 'val', 'test'} loaders of RGB tensors in [0, 1].

    No colour augmentation: jitter would change the target colours and teach
    the model wrong plumage colours. Only geometry is augmented.
    """
    from src.data.dataset import CubImageDataset

    train_hf, test_hf = load_cub()
    idx = split_indices(train_hf, test_hf, seed=seed)
    train_tf, eval_tf = _color_transforms(image_size)
    datasets = {
        "train": CubImageDataset(train_hf, idx["train"], train_tf),
        "val": CubImageDataset(train_hf, idx["val"], eval_tf),
        "test": CubImageDataset(test_hf, idx["test"], eval_tf),
    }
    return make_loaders(datasets, batch_size, num_workers, drop_last_train=True)


def collate_captions(batch):
    """Images stacked; captions flattened and padded, with the image each came from.

    Returns (images, tokens (N, T), image_index (N,), dataset positions (B,)).
    """
    from src.data.captions import SPECIALS

    pad = SPECIALS.index("<pad>")
    imgs = torch.stack([b[0] for b in batch])
    caps = [(torch.tensor(c), j) for j, b in enumerate(batch) for c in b[1]]
    tokens = torch.nn.utils.rnn.pad_sequence([c for c, _ in caps], batch_first=True,
                                             padding_value=pad)
    owner = torch.tensor([j for _, j in caps])
    positions = torch.tensor([b[2] for b in batch])
    return imgs, tokens, owner, positions


def build_caption_loaders(vocab, image_size=224, batch_size=32, num_workers=2,
                          max_len=40, seed=SEED, augment=True):
    """{'train', 'val', 'test'} loaders yielding collate_captions batches.

    Augmentation is geometric only (mild crop + flip): colours and the bird's
    overall shape must still match its captions.
    """
    from torchvision import transforms as T

    from src.data.dataset import CubCaptionDataset
    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

    train_hf, test_hf = load_cub()
    idx = split_indices(train_hf, test_hf, seed=seed)
    eval_tf = get_eval_transform(image_size)
    train_tf = T.Compose([T.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
                          T.RandomHorizontalFlip(), T.ToTensor(),
                          T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]) if augment else eval_tf
    datasets = {
        "train": CubCaptionDataset(train_hf, idx["train"], train_tf, vocab, max_len),
        "val": CubCaptionDataset(train_hf, idx["val"], eval_tf, vocab, max_len),
        "test": CubCaptionDataset(test_hf, idx["test"], eval_tf, vocab, max_len),
    }
    return {
        name: DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                         num_workers=num_workers, collate_fn=collate_captions,
                         pin_memory=torch.cuda.is_available(),
                         persistent_workers=num_workers > 0)
        for name, ds in datasets.items()
    }
