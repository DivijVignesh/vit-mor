# vision_dataset/load_dataset.py

import os
import tarfile
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image

try:
    import nvidia.dali as dali
    import nvidia.dali.fn as fn
    import nvidia.dali.types as types
    from nvidia.dali.plugin.pytorch import DALIGenericIterator
    DALI_AVAILABLE = True
except ImportError:
    DALI_AVAILABLE = False
    print("NVIDIA DALI not available. Falling back to standard PyTorch DataLoader.")

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGENETTE_FOLDER = "imagenette2-320"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def download_and_extract_imagenette(root: str):
    archive_path = os.path.join(root, "imagenette2-320.tgz")
    extract_path = os.path.join(root, IMAGENETTE_FOLDER)

    if os.path.isdir(extract_path):
        print(f"Imagenette dataset is already downloaded and extracted at {extract_path}")
        return extract_path

    os.makedirs(root, exist_ok=True)

    if not os.path.isfile(archive_path):
        print(f"Downloading Imagenette 320px dataset to {archive_path} ...")
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded / total_size * 100, 100)
            print(f"\rDownloading: {percent:.2f}%", end="", flush=True)
        urllib.request.urlretrieve(IMAGENETTE_URL, archive_path, reporthook=show_progress)
        print("\nDownload completed.")

    print("Extracting dataset...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=root)
    print("Extraction complete.")

    return extract_path


def get_imagenette_transforms(image_size=320, is_training=True):
    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])


class ImagenetteDataset(Dataset):
    def __init__(self, root: str, split: str, image_size: int = 320):
        """
        root: base directory where imagenette2-320 is downloaded
        split: "train" or "val"
        """
        base_dir = download_and_extract_imagenette(root)
        split_dir = "train" if split == "train" else "val"
        data_dir = os.path.join(base_dir, split_dir)

        if not os.path.isdir(data_dir):
            raise RuntimeError(f"Expected Imagenette split directory at {data_dir} not found after extraction.")

        self.transform = get_imagenette_transforms(image_size, is_training=(split == "train"))
        self.dataset = ImageFolder(root=data_dir, transform=self.transform)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return {"pixel_values": img, "labels": torch.tensor(label, dtype=torch.long)}


if DALI_AVAILABLE:
    class ImagenetteDALIPipeline(dali.pipeline.Pipeline):
        def __init__(self, batch_size, num_threads, device_id, data_dir, image_size, is_training=True, seed=42):
            super(ImagenetteDALIPipeline, self).__init__(batch_size, num_threads, device_id, seed=seed)
            self.data_dir = data_dir
            self.is_training = is_training
            self.image_size = image_size

        def define_graph(self):
            jpegs, labels = fn.readers.file(
                file_root=self.data_dir,
                random_shuffle=self.is_training
            )
            images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)

            if self.is_training:
                # Basic geometric augmentations that maintain shape consistency
                images = fn.random_resized_crop(images, device="gpu", size=[self.image_size, self.image_size])
                images = fn.flip(images, device="gpu", horizontal=fn.coin_flip())
                
                # Color augmentations (these maintain tensor shape)
                images = fn.brightness_contrast(
                    images, 
                    device="gpu",
                    brightness=fn.random.uniform(range=[0.85, 1.15]),
                    contrast=fn.random.uniform(range=[0.85, 1.15])
                )
                
                images = fn.saturation(
                    images,
                    device="gpu", 
                    saturation=fn.random.uniform(range=[0.8, 1.2])
                )
                
                images = fn.hue(
                    images,
                    device="gpu",
                    hue=fn.random.uniform(range=[-0.05, 0.05])
                )
                
                # Final normalization
                output = fn.crop_mirror_normalize(
                    images,
                    device="gpu",
                    dtype=types.FLOAT,
                    output_layout="CHW", 
                    mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
                    std=[0.229 * 255, 0.224 * 255, 0.225 * 255]
                )
            else:
                # For validation, use crop_mirror_normalize directly with crop_w and crop_h
                # This automatically centers the crop
                resize_size = int(self.image_size * 1.14)
                resized = fn.resize(images, device="gpu", resize_shorter=resize_size)
                output = fn.crop_mirror_normalize(
                    resized,
                    device="gpu",
                    crop=[self.image_size, self.image_size],  # This will center crop
                    dtype=types.FLOAT,
                    output_layout="CHW",
                    mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
                    std=[0.229 * 255, 0.224 * 255, 0.225 * 255]
                )
            
            return output, labels.gpu()



        # def define_graph(self):
        #     jpegs, labels = fn.readers.file(
        #         file_root=self.data_dir,
        #         random_shuffle=self.is_training
        #     )
        #     images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)

        #     if self.is_training:
        #         images = fn.random_resized_crop(images, device="gpu", size=[self.image_size, self.image_size])
        #         images = fn.flip(images, device="gpu", horizontal=fn.coin_flip())
        #         output = fn.crop_mirror_normalize(
        #             images,
        #             device="gpu",
        #             dtype=types.FLOAT,
        #             output_layout="CHW", 
        #             mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
        #             std=[0.229 * 255, 0.224 * 255, 0.225 * 255]
        #         )
        #     else:
        #         # For validation, use crop_mirror_normalize directly with crop_w and crop_h
        #         # This automatically centers the crop
        #         resize_size = int(self.image_size * 1.14)
        #         resized = fn.resize(images, device="gpu", resize_shorter=resize_size)
        #         output = fn.crop_mirror_normalize(
        #             resized,
        #             device="gpu",
        #             crop=[self.image_size, self.image_size],  # This will center crop
        #             dtype=types.FLOAT,
        #             output_layout="CHW",
        #             mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
        #             std=[0.229 * 255, 0.224 * 255, 0.225 * 255]
        #         )
            
        #     return output, labels.gpu()





    class ImagenetteDALIDataset:
        def __init__(self, root: str, split: str, batch_size: int, device_id=0, num_threads=4, image_size=224):
            base_dir = download_and_extract_imagenette(root)
            split_dir = "train" if split == "train" else "val"
            self.data_dir = os.path.join(base_dir, split_dir)
            
            if not os.path.isdir(self.data_dir):
                raise RuntimeError(f"Expected Imagenette split directory at {self.data_dir} not found after extraction.")
            
            self.batch_size = batch_size
            self.is_training = (split == "train")
            self.dataset_size = self._count_samples()
            
            # Create DALI pipeline
            self.pipeline = ImagenetteDALIPipeline(
                batch_size=batch_size,
                num_threads=num_threads,
                device_id=device_id,
                data_dir=self.data_dir,
                image_size=image_size,
                is_training=self.is_training
            )
            self.pipeline.build()
            
            # Create DALI iterator
            self.dali_iterator = DALIGenericIterator(
                [self.pipeline],
                ['data', 'label'],
                size=self.dataset_size,
                auto_reset=True,
                fill_last_batch=False
            )
            
            # Store samples for indexing (fallback)
            self._samples = None

        def _count_samples(self):
            count = 0
            for class_dir in os.listdir(self.data_dir):
                class_path = os.path.join(self.data_dir, class_dir)
                if os.path.isdir(class_path):
                    count += len([f for f in os.listdir(class_path) 
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            return count

        def __len__(self):
            return self.dataset_size

        def __getitem__(self, idx):
            # Fallback: DALI doesn't support indexing, so use regular ImageFolder
            if self._samples is None:
                from torchvision.datasets import ImageFolder
                self._samples = ImageFolder(self.data_dir, transform=get_imagenette_transforms(224, self.is_training))
            
            img, label = self._samples[idx]
            return {"pixel_values": img, "labels": torch.tensor(label, dtype=torch.long)}

        def __iter__(self):
            for batch in self.dali_iterator:
                data = batch[0]['data']
                labels = batch[0]['label'].squeeze().long()
                yield {'pixel_values': data, 'labels': labels}


def load_vision_dataset_from_config(cfg):
    """
    Returns:
      train_dataset: Dataset for training
      val_dataset: Dataset for validation
    """
    root = os.path.join(DATA_DIR)
    use_dali = cfg.get('use_dali', True) and DALI_AVAILABLE
    
    if use_dali:
        print("Using NVIDIA DALI for data loading...")
        train_ds = ImagenetteDALIDataset(
            root=root, 
            split="train", 
            batch_size=cfg.get('per_device_train_batch_size', 32),
            num_threads=cfg.get('dataloader_num_workers', 4),
            image_size=cfg.get('image_size', 224)
        )
        val_ds = ImagenetteDALIDataset(
            root=root, 
            split="val", 
            batch_size=cfg.get('per_device_train_batch_size', 32),
            num_threads=cfg.get('dataloader_num_workers', 4),
            image_size=cfg.get('image_size', 224)
        )
    else:
        print("Using standard PyTorch DataLoader...")
        train_ds = ImagenetteDataset(root=root, split="train", image_size=cfg.get('image_size', 224))
        val_ds = ImagenetteDataset(root=root, split="val", image_size=cfg.get('image_size', 224))
    
    print("Train data length", len(train_ds))
    return train_ds, val_ds


# Example DataLoader usage (only needed for non-DALI):
# train_ds, val_ds = load_vision_dataset_from_config(cfg)
# if not cfg.get('use_dali', False):
#     train_loader = DataLoader(train_ds, batch_size=cfg.per_device_train_batch_size,
#                               shuffle=True, num_workers=cfg.dataloader_num_workers, pin_memory=True)
#     val_loader = DataLoader(val_ds, batch_size=cfg.per_device_train_batch_size,
#                             shuffle=False, num_workers=cfg.dataloader_num_workers, pin_memory=True)
