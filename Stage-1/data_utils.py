import json
from pathlib import Path
from typing import List
import os.path

import PIL
import PIL.Image
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

base_path = Path(__file__).absolute().parents[1].absolute()


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class SquarePad:
    """
    Square pad the input image with zero padding
    """

    def __init__(self, size: int):
        """
        For having a consistent preprocess pipeline with CLIP we need to have the preprocessing output dimension as
        a parameter
        :param size: preprocessing output dimension
        """
        self.size = size

    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = [hp, vp, hp, vp]
        return F.pad(image, padding, 0, 'constant')


class TargetPad:
    """
    Pad the image if its aspect ratio is above a target ratio.
    Pad the image to match such target ratio
    """

    def __init__(self, target_ratio: float, size: int):
        """
        :param target_ratio: target ratio
        :param size: preprocessing output dimension
        """
        self.size = size
        self.target_ratio = target_ratio

    def __call__(self, image):
        w, h = image.size
        actual_ratio = max(w, h) / min(w, h)
        if actual_ratio < self.target_ratio:  # check if the ratio is above or below the target ratio
            return image
        # rescale the pad to match the target ratio
        scaled_max_wh = max(w, h) / self.target_ratio
        hp = max(int((scaled_max_wh - w) / 2), 0)
        vp = max(int((scaled_max_wh - h) / 2), 0)
        padding = [hp, vp, hp, vp]
        return F.pad(image, padding, 0, 'constant')


def squarepad_transform(dim: int):
    """
    CLIP-like preprocessing transform on a square padded image
    :param dim: image output dimension
    :return: CLIP-like torchvision Compose transform
    """
    return Compose([
        SquarePad(dim),
        Resize(dim, interpolation=PIL.Image.BICUBIC),
        CenterCrop(dim),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])


def targetpad_transform(target_ratio: float, dim: int):
    """
    CLIP-like preprocessing transform computed after using TargetPad pad
    :param target_ratio: target ratio for TargetPad
    :param dim: image output dimension
    :return: CLIP-like torchvision Compose transform
    """
    return Compose([
        TargetPad(target_ratio, dim),
        Resize(dim, interpolation=PIL.Image.BICUBIC),
        CenterCrop(dim),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])


class FashionIQDataset(Dataset):
    """
    FashionIQ dataset class which manage FashionIQ data.
    The dataset can be used in 'relative' or 'classic' mode:
        - In 'classic' mode the dataset yield tuples made of (image_name, image)
        - In 'relative' mode the dataset yield tuples made of:
            - (reference_image, target_image, image_captions) when split == train
            - (reference_name, target_name, image_captions) when split == val
            - (reference_name, reference_image, image_captions) when split == test
    The dataset manage an arbitrary numbers of FashionIQ category, e.g. only dress, dress+toptee+shirt, dress+shirt...
    """

    def __init__(self, split: str, dress_types: List[str], mode: str, preprocess: callable):
        """
        :param split: dataset split, should be in ['test', 'train', 'val']
        :param dress_types: list of fashionIQ category
        :param mode: dataset mode, should be in ['relative', 'classic']:
            - In 'classic' mode the dataset yield tuples made of (image_name, image)
            - In 'relative' mode the dataset yield tuples made of:
                - (reference_image, target_image, image_captions) when split == train
                - (reference_name, target_name, image_captions) when split == val
                - (reference_name, reference_image, image_captions) when split == test
        :param preprocess: function which preprocesses the image
        """
        self.mode = mode
        self.dress_types = dress_types
        self.split = split

        if mode not in ['relative', 'classic']:
            raise ValueError("mode should be in ['relative', 'classic']")
        if split not in ['test', 'train', 'val']:
            raise ValueError("split should be in ['test', 'train', 'val']")
        for dress_type in dress_types:
            if dress_type not in ['dress', 'shirt', 'toptee']:
                raise ValueError(
                    "dress_type should be in ['dress', 'shirt', 'toptee']")

        self.preprocess = preprocess

        # get triplets made by (reference_image, target_image, a pair of relative captions)
        # is called a type hint. It tells programmers (and IDEs like VS Code):
        # i = 0
        # j = 0
        self.triplets: List[dict] = []
        for dress_type in dress_types:
            # i = i+1
            # j = len(self.triplets)
            with open(base_path / 'fashionIQ_dataset' / 'captions' / f'cap.{dress_type}.{split}.json') as f:
                self.triplets.extend(json.load(f))
        # i = 0
        # j =  0
        # get the image names
        self.image_names: list = []
        for dress_type in dress_types:
            # i = i + 1
            # j = len(self.image_names)
            with open(base_path / 'fashionIQ_dataset' / 'image_splits' / f'split.{dress_type}.{split}.json') as f:
                self.image_names.extend(json.load(f))

        print(
            f"FashionIQ {split} - {dress_types} dataset in {mode} mode initialized")

    def __getitem__(self, index):
        try:
            if self.mode == 'relative':
                image_captions = self.triplets[index]['captions']
                # now candidate image become reference image
                reference_name = self.triplets[index]['candidate']

                if self.split == 'train':
                    # candidate image handling
                    reference_image_path = base_path / 'fashionIQ_dataset' / \
                        'images_png' / f"{reference_name}.png"
                    if os.path.exists(reference_image_path):
                        reference_image = self.preprocess(
                            PIL.Image.open(reference_image_path))

                    # target image handling
                    target_name = self.triplets[index]['target']
                    target_image_path = base_path / 'fashionIQ_dataset' / \
                        'images_png' / f"{target_name}.png"
                    if os.path.exists(target_image_path):
                        target_image = self.preprocess(
                            PIL.Image.open(target_image_path))

                        # return reference_image, target_image, image_captions
                        return reference_image, target_image, image_captions, reference_name

                elif self.split == 'val':
                    # reference_image_path = base_path / 'fashionIQ_dataset' / 'images' / f"{reference_name}.jpg"
                    # if os.path.exists(reference_image_path):
                    #     reference_image = self.preprocess(PIL.Image.open(reference_image_path))
                    target_name = self.triplets[index]['target']
                    return reference_name, target_name, image_captions

                elif self.split == 'test':
                    reference_image_path = base_path + str("/") + "fashionIQ_dataset" + str(
                        "/") + 'images_png' + str("/") + f"{reference_name}.png"
                    if os.path.exists(reference_image_path):
                        reference_image = self.preprocess(
                            PIL.Image.open(reference_image_path))
                        return reference_name, reference_image, image_captions

            elif self.mode == 'classic':
                image_name = self.image_names[index]
                image_path = base_path / 'fashionIQ_dataset' / \
                    'images_png' / f"{image_name}.png"
                image = self.preprocess(PIL.Image.open(image_path))
                return image_name, image

            else:
                raise ValueError("mode should be in ['relative', 'classic']")
        except Exception as e:
            print(f"Exception: {e}")

    def __len__(self):
        if self.mode == 'relative':
            return len(self.triplets)
        elif self.mode == 'classic':
            return len(self.image_names)
        else:
            raise ValueError("mode should be in ['relative', 'classic']")


class CIRRDataset(Dataset):
    """
       CIRR dataset class which manage CIRR data
       The dataset can be used in 'relative' or 'classic' mode:
           - In 'classic' mode the dataset yield tuples made of (image_name, image)
           - In 'relative' mode the dataset yield tuples made of:
                - (reference_image, target_image, rel_caption) when split == train
                - (reference_name, target_name, rel_caption, group_members) when split == val
                - (pair_id, reference_name, rel_caption, group_members) when split == test1
    """

    def __init__(self, split: str, mode: str, preprocess: callable):
        """
        :param split: dataset split, should be in ['test', 'train', 'val']
        :param mode: dataset mode, should be in ['relative', 'classic']:
                  - In 'classic' mode the dataset yield tuples made of (image_name, image)
                  - In 'relative' mode the dataset yield tuples made of:
                        - (reference_image, target_image, rel_caption) when split == train
                        - (reference_name, target_name, rel_caption, group_members) when split == val
                        - (pair_id, reference_name, rel_caption, group_members) when split == test1
        :param preprocess: function which preprocesses the image
        """
        self.preprocess = preprocess
        self.mode = mode
        self.split = split

        if split not in ['test1', 'train', 'val']:
            raise ValueError("split should be in ['test1', 'train', 'val']")
        if mode not in ['relative', 'classic']:
            raise ValueError("mode should be in ['relative', 'classic']")

        # get triplets made by (reference_image, target_image, relative caption)
        with open(base_path / 'cirr_dataset' / 'cirr' / 'captions' / f'cap.rc2.{split}.json') as f:
            self.triplets = json.load(f)

        # get a mapping from image name to relative path
        with open(base_path / 'cirr_dataset' / 'cirr' / 'image_splits' / f'split.rc2.{split}.json') as f:
            self.name_to_relpath = json.load(f)

        print(f"CIRR {split} dataset in {mode} mode initialized")

    def __getitem__(self, index):
        try:
            if self.mode == 'relative':
                group_members = self.triplets[index]['img_set']['members']
                reference_name = self.triplets[index]['reference']
                rel_caption = self.triplets[index]['caption']

                if self.split == 'train':
                    reference_image_path = base_path / 'cirr_dataset' / \
                        self.name_to_relpath[reference_name]
                    reference_image = self.preprocess(
                        PIL.Image.open(reference_image_path))
                    target_hard_name = self.triplets[index]['target_hard']
                    target_image_path = base_path / 'cirr_dataset' / \
                        self.name_to_relpath[target_hard_name]
                    target_image = self.preprocess(
                        PIL.Image.open(target_image_path))
                    # return reference_image, target_image, rel_caption
                    return reference_image, target_image, rel_caption, reference_name

                elif self.split == 'val':
                    target_hard_name = self.triplets[index]['target_hard']
                    return reference_name, target_hard_name, rel_caption, group_members

                elif self.split == 'test1':
                    pair_id = self.triplets[index]['pairid']
                    return pair_id, reference_name, rel_caption, group_members

            elif self.mode == 'classic':
                image_name = list(self.name_to_relpath.keys())[index]
                image_path = base_path / 'cirr_dataset' / \
                    self.name_to_relpath[image_name]
                im = PIL.Image.open(image_path)
                image = self.preprocess(im)
                return image_name, image

            else:
                raise ValueError("mode should be in ['relative', 'classic']")

        except Exception as e:
            print(f"Exception: {e}")

    def __len__(self):
        if self.mode == 'relative':
            return len(self.triplets)
        elif self.mode == 'classic':
            return len(self.name_to_relpath)
        else:
            raise ValueError("mode should be in ['relative', 'classic']")

class Fashion200KDataset(Dataset):
    """
    Fashion200K dataset for ConFus-Net.

    Modes:
        train + relative:
            (reference_image, target_image, modification, reference_name)

        test + relative:
            (reference_name, target_caption, modification)

        train/test + classic:
            (image_name, image)

    Test queries are loaded from test_queries.txt.
    """

    def __init__(self, split: str, mode: str, preprocess: callable):
        import random
        from collections import defaultdict

        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        if mode not in ("relative", "classic"):
            raise ValueError("mode must be 'relative' or 'classic'")

        self.split = split
        self.mode = mode
        self.preprocess = preprocess
        self.dataset_path = Path(
            "/home/ikhlaq/CIR_Project/Fashion-200K"
        )
        self.imgs = []
        self.test_queries = []

        label_dir = self.dataset_path / "labels"
        label_files = sorted(label_dir.glob(f"*{split}*"))

        if not label_files:
            raise FileNotFoundError(
                f"No {split} label files found in {label_dir}"
            )

        def clean_caption(caption):
            return (caption.strip()
                    .replace(".", "dotmark")
                    .replace("?", "questionmark")
                    .replace("&", "andmark")
                    .replace("*", "starmark"))

        for label_file in label_files:
            with open(label_file, encoding="utf-8") as f:
                for line_number, line in enumerate(f, 1):
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < 3:
                        raise ValueError(
                            f"Invalid annotation: {label_file}:"
                            f"{line_number}"
                        )

                    self.imgs.append({
                        "file_path": fields[0],
                        "caption": clean_caption(fields[2])
                    })

        self.name_to_index = {
            img["file_path"]: idx
            for idx, img in enumerate(self.imgs)
        }

        if len(self.name_to_index) != len(self.imgs):
            raise ValueError("Duplicate Fashion200K image paths")

        if split == "train":
            caption_to_indices = defaultdict(list)
            for idx, img in enumerate(self.imgs):
                caption_to_indices[img["caption"]].append(idx)

            parent_to_captions = defaultdict(set)

            for caption in caption_to_indices:
                words = caption.split()
                for pos in range(len(words)):
                    parent = " ".join(
                        words[:pos] + words[pos + 1:]
                    )
                    parent_to_captions[parent].add(caption)

            self.caption_to_indices = dict(caption_to_indices)
            self.parent_to_captions = {
                parent: sorted(captions)
                for parent, captions in parent_to_captions.items()
                if len(captions) >= 2
            }

            self.image_parents = defaultdict(list)

            for parent, captions in self.parent_to_captions.items():
                for caption in captions:
                    for idx in self.caption_to_indices[caption]:
                        self.image_parents[idx].append(parent)

            self.modifiable_indices = sorted(self.image_parents)

            if not self.modifiable_indices:
                raise ValueError(
                    "No modifiable Fashion200K training images found"
                )

        else:
            query_file = self.dataset_path / "test_queries.txt"

            with open(query_file, encoding="utf-8") as f:
                for line_number, line in enumerate(f, 1):
                    fields = line.split()
                    if len(fields) != 2:
                        raise ValueError(
                            f"Invalid test query at line {line_number}"
                        )

                    reference_name, target_name = fields

                    if (reference_name not in self.name_to_index
                            or target_name not in self.name_to_index):
                        raise ValueError(
                            f"Unknown image in test query line "
                            f"{line_number}"
                        )

                    reference_caption = self.imgs[
                        self.name_to_index[reference_name]
                    ]["caption"]

                    target_caption = self.imgs[
                        self.name_to_index[target_name]
                    ]["caption"]

                    modification = self._get_modification(
                        reference_caption, target_caption
                    )

                    self.test_queries.append({
                        "reference_name": reference_name,
                        "target_name": target_name,
                        "target_caption": target_caption,
                        "modification": modification
                    })

        print(
            f"Fashion200K {split} dataset initialized "
            f"in {mode} mode: {len(self.imgs)} images"
        )

    @staticmethod
    def _get_modification(source_caption, target_caption):
        source_words = source_caption.split()
        target_words = target_caption.split()

        removed = [
            word for word in source_words
            if word not in target_words
        ]
        added = [
            word for word in target_words
            if word not in source_words
        ]

        if not removed or not added:
            raise ValueError(
                "Cannot determine a one-word modification: "
                f"{source_caption!r} -> {target_caption!r}"
            )

        return f"replace {removed[0]} with {added[0]}"

    def _load_image(self, image_name):
        image_path = self.dataset_path / image_name

        with PIL.Image.open(image_path) as img:
            image = img.convert("RGB")
            return self.preprocess(image)

    def __len__(self):
        if self.mode == "classic":
            return len(self.imgs)

        if self.split == "train":
            return len(self.modifiable_indices)

        return len(self.test_queries)

    def __getitem__(self, index):
        import random

        if self.mode == "classic":
            image_name = self.imgs[index]["file_path"]
            return image_name, self._load_image(image_name)

        if self.split == "test":
            query = self.test_queries[index]
            return (
                query["reference_name"],
                query["target_caption"],
                query["modification"]
            )

        reference_idx = self.modifiable_indices[index]
        reference = self.imgs[reference_idx]

        parent = random.choice(
            self.image_parents[reference_idx]
        )

        candidate_captions = [
            caption
            for caption in self.parent_to_captions[parent]
            if caption != reference["caption"]
        ]

        target_caption = random.choice(candidate_captions)
        target_idx = random.choice(
            self.caption_to_indices[target_caption]
        )

        target = self.imgs[target_idx]

        modification = self._get_modification(
            reference["caption"],
            target["caption"]
        )

        return (
            self._load_image(reference["file_path"]),
            self._load_image(target["file_path"]),
            modification,
            reference["file_path"]
        )

