# augmentation + normalization pipelines
#
# Two training policies:
#   light : Milestone 1 (crop, flip, mild colour jitter). Kept so old configs
#           still reproduce their results.
#   heavy : Milestone 2 anti-overfitting policy. Every op is chosen for birds:
#           - RandomResizedCrop down to 25% of the area: the bird is often small
#             and off-centre, so the model must recognise partial views.
#           - TrivialAugmentWide: one random photometric/geometric op per image
#             with a random strength, no tuning needed (Muller & Hutter, 2021).
#           - Light colour jitter only: plumage colour IS the class signal for
#             many species (e.g. warblers), so hue is never changed.
#           - Small rotation: perched birds appear at many angles.
#           - Gaussian blur: CUB contains blurry photos (see EDA blur plot).
#           - RandomErasing: hides a random patch so the model cannot rely on
#             one part (e.g. only the head), it must use the whole bird.
#           MixUp / CutMix are batch-level and live in src/training/mixing.py.
from torchvision import transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _light(size):
    return [
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]


def _heavy(size, erasing=0.25):
    return [
        T.RandomResizedCrop(size, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3),
                            antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(15)], p=0.3),
        T.TrivialAugmentWide(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.0),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.1),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=erasing, scale=(0.02, 0.25), value="random"),
    ]


POLICIES = {"light": _light, "heavy": _heavy}


def get_train_transform(size=128, policy="light", **kwargs):
    if policy not in POLICIES:
        raise ValueError(f"unknown augmentation '{policy}', choose from {sorted(POLICIES)}")
    return T.Compose(POLICIES[policy](size, **kwargs))


def get_eval_transform(size=128):
    """Resize the short side to 1.15x, then centre-crop (~ImageNet 256 -> 224)."""
    return T.Compose([
        T.Resize(int(size * 1.15)),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_tta_views(x):
    """Test-time augmentation views of a normalized batch: original + mirror."""
    return [x, x.flip(-1)]
