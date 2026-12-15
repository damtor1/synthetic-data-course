"""Meeting 1: the two classical ways to add Egyptian Mau training examples.

Both functions are yours to write; `uv run synth-train --method oversample` or
`--method augment` uses them.
"""

import random

from PIL import Image
from torchvision import transforms

# First variant (m1-augment): stronger affine geometry and colour/hue jitter.
AUGMENT_TRANSFORM_V1 = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=15,
            translate=(0.08, 0.08),
            scale=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
        ),
    ]
)

# Second variant (m1-augment-v2): milder rotation and colour jitter without hue shift.
AUGMENT_TRANSFORM_V2 = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(
            degrees=8,
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ColorJitter(
            brightness=0.1, contrast=0.1, saturation=0.1
        ),
    ]
)

AUGMENT_TRANSFORM = AUGMENT_TRANSFORM_V2


def oversample(
    minority_photos: list[str], budget: int, rng: random.Random
) -> list[str]:
    """Choose which Egyptian Mau training photos to repeat.

    Return a list of exactly `budget` names taken from `minority_photos`; names
    may repeat. Repeat the photos as evenly as possible and use `rng` for every
    random choice, so a run can be reproduced from its seed.
    """
    full_repeats, remainder = divmod(budget, len(minority_photos))
    chosen = list(minority_photos) * full_repeats
    chosen.extend(rng.sample(list(minority_photos), remainder))
    rng.shuffle(chosen)
    return chosen


def augment(image: Image.Image) -> Image.Image:
    """Return a randomly transformed copy of one Egyptian Mau training photo.

    Uses the second (milder) augmentation variant (`AUGMENT_TRANSFORM_V2`).
    The training script calls this every time an added copy is loaded, so each
    epoch sees a new variant. Keep the cat recognisable.
    """
    return AUGMENT_TRANSFORM(image)


def augment_v1(image: Image.Image) -> Image.Image:
    """Return a copy transformed with the first (stronger) variant (`m1-augment`)."""
    return AUGMENT_TRANSFORM_V1(image)
