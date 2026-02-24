import random
import torchvision.transforms.functional as TF
import torchvision.transforms as T


class SegTransform:
    def __init__(self, augment=True):
        self.augment = augment

        # brightness augmentation ONLY for image
        self.color = T.ColorJitter(brightness=0.3)

    def __call__(self, image, mask):

        # ---- resize both ----
        image = TF.resize(image, (224, 224))
        mask = TF.resize(mask, (224, 224))

        if self.augment:

            # ---- geometric transforms (paired) ----
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

            # ---- brightness ONLY image ----
            image = self.color(image)

        # ---- tensor conversion ----
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)

        # ---- binarize mask ----
        mask = (mask > 0).float()

        return image, mask