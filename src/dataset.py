import os
import glob
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder


def load_metadata(base_path):
    metadata_path = os.path.join(base_path, "HAM10000_metadata.csv")
    df = pd.read_csv(metadata_path)

    image_path_1 = os.path.join(base_path, "HAM10000_images_part_1")
    image_path_2 = os.path.join(base_path, "HAM10000_images_part_2")

    image_paths = {}
    all_images = glob.glob(os.path.join(image_path_1, "*.jpg")) + \
                 glob.glob(os.path.join(image_path_2, "*.jpg"))

    for img_path in all_images:
        image_id = os.path.basename(img_path).replace(".jpg", "")
        image_paths[image_id] = img_path

    df["path"] = df["image_id"].map(image_paths)

    if df["path"].isnull().sum() != 0:
        raise ValueError("Some images are missing. Check dataset paths.")

    le = LabelEncoder()
    df["label"] = le.fit_transform(df["dx"])

    return df, le


class HAMDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "path"]
        label = self.df.loc[idx, "label"]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label
