import torch
from torch.utils.data import Dataset, DataLoader
from skimage import io, transform
import os
import numpy as np
import lmdb
import cv2
import random
from PIL import Image, ImageOps
import torchvision.transforms.functional as T

def padding(img,expected_size):
    img = T.to_pil_image(img)
    desired_size = expected_size
    delta_width = desired_size - img.size[0]
    delta_height = desired_size - img.size[1]
    pad_width = delta_width //2
    pad_height = delta_height //2
    padding = (pad_width,pad_height,delta_width-pad_width,delta_height-pad_height)
    return T.pil_to_tensor(ImageOps.expand(img, padding))

class dresscode_dataset(Dataset):
    """DRESSCODE dataset."""

    def __init__(self, data_dir, batchsize, transform=None):
        self.root_dir = data_dir
        self.files = os.listdir(self.root_dir)
        self.num_imgs = len(self.files)
        self.transform = transform
        self.batchsize = batchsize
        self.representations = ["human_image", "human_segmentation", "fashion_image_stock"]

        self.prepare_data()

    def prepare_data(self):
        self.indices = {}
        
        # add ids for each representation
        for k in self.representations:
            if k == "txt":
                continue
            files = os.listdir(os.path.join(self.root_dir, k))
            self.indices[k] = []
            for file_name in files:
                name = os.path.splitext(file_name)[0]
                id = name.split("_")[0]

                self.indices[k].append(id)

        # only choose overlapping ids
        self.set_indices = set(self.indices[list(self.representations)[0]])

        for k in self.representations:
            if k == "txt":
                continue
            self.set_indices = (self.set_indices & set(self.indices[k]))
        
        self.list_indices = list(self.set_indices)
        self.list_indices.sort()

    def __len__(self):
        return len(self.list_indices)


    def __getitem__(self, idx):
        np.random.seed()
                
        idx = np.random.randint(0, len(self.list_indices))
        id = self.list_indices[idx]

        human_image_name = os.path.join(self.root_dir, "human_image", f"{id}_0.jpg")
        image = io.imread(human_image_name)
        segmentation_image_name = os.path.join(self.root_dir, "human_segmentation", f"{id}_0.png")
        segmentation = io.imread(segmentation_image_name)
        fashion_image_stock_name = os.path.join(self.root_dir, "fashion_image_stock", f"{id}_1.jpg")
        fashion_image = io.imread(fashion_image_stock_name)

        image = image * 1.0 / 255.0
        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)

        segmentation = segmentation * 1.0 / 255.0
        segmentation = torch.from_numpy(segmentation)
        segmentation = segmentation.permute(2, 0, 1)

        fashion_image = fashion_image * 1.0 / 255.0
        fashion_image = torch.from_numpy(fashion_image)
        fashion_image = fashion_image.permute(2, 0, 1)

        if self.transform:
            image = self.transform(image)
            segmentation = self.transform(segmentation)
            fashion_image = self.transform(fashion_image)


        return {
            "human_image": padding(image, expected_size=1024),
            "human_segmentation": padding(segmentation, expected_size=1024),
            "fashion_image_stock": padding(fashion_image, expected_size=1024)
        } 


class celeba_hq_dataset(Dataset):
    """CelebA HQ dataset."""

    def __init__(self, data_dir, batchsize, transform=None):
        self.root_dir = data_dir
        self.num_imgs = len(os.listdir(self.root_dir))
        self.transform = transform
        self.batchsize = batchsize

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        np.random.seed()
        idx = np.random.randint(0, self.num_imgs)
        img_name = os.path.join(self.root_dir, '%d.jpg'%(idx))
        image = io.imread(img_name)
        image = image * 1.0 / 255.0
        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)

        if self.transform:
            image = self.transform(image)

        return image



class afhq_dataset(Dataset):
    """AFHQ dataset."""

    def __init__(self, data_dir, batchsize, category='cat', transform=None):
        self.root_dir = os.path.join(data_dir, category)
        self.files = os.listdir(self.root_dir)
        self.num_imgs = len(self.files)
        self.transform = transform
        self.batchsize = batchsize

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        np.random.seed()
        while True:
            try:
                idx = np.random.randint(0, self.num_imgs)
                img_name = os.path.join(self.root_dir, '%s'%(self.files[idx]))
                image = io.imread(img_name)
                break
            except:
                continue
        image = image * 1.0 / 255.0
        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)

        if self.transform:
            image = self.transform(image)

        return image


