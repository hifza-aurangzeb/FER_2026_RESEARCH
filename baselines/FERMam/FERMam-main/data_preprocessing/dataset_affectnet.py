import torch.utils.data as data
import cv2
import numpy as np
import pandas as pd
import os
import random
from torchvision.datasets import DatasetFolder, ImageFolder

class Affectdataset(data.Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root = Path(root)
        self.transform = transform

        csv_file = self.root / ("train_7class.csv" if train else "val_7class.csv")

        self.samples = []
        self.targets = []

        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                img_path = self.root / row["subDirectory_filePath"]
                label = int(row["expression"])

                self.samples.append(str(img_path))
                self.targets.append(label)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = cv2.imread(self.samples[idx])
        img = img[:, :, ::-1]  # BGR → RGB

        label = self.targets[idx]

        if self.transform:
            img = self.transform(img)

        return img, label
        #######################################################################################

    def __len__(self):
        return len(self.file_paths)

    def get_labels(self):
        return self.target

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        image = cv2.imread(path)
        image = image[:, :, ::-1]  # BGR to RGB
        target = self.target[idx]
        if self.train:
            if self.basic_aug and random.uniform(0, 1) > 0.5:
                index = random.randint(0, 1)
                image = self.aug_func[index](image)

        if self.transform is not None:
            image = self.transform(image)

        return image, target


def add_gaussian_noise(image_array, mean=0.0, var=30):
    std = var**0.5
    noisy_img = image_array + np.random.normal(mean, std, image_array.shape)
    noisy_img_clipped = np.clip(noisy_img, 0, 255).astype(np.uint8)
    return noisy_img_clipped

def flip_image(image_array):
    return cv2.flip(image_array, 1)

# import numpy as np
# import glob
# from os.path import *
#
# ######################Train set  7class: 283901   8class :287651
# path = ("/home/cezheng/HPE/emotion/dataset/AffectNet/train_set/annotations")
# files =  sorted(glob.glob(path + '/*_exp.npy'))
# id_file = []
# label = []
# for i in range(len(files)):
#     if np.load(files[i]).astype(int)<7:
#         id_file.append(files[i][66:-8])
#         label.append(np.array(np.load(files[i])).tolist())
# print(len(files))
# print("af", len(label))
#
# with open('train_annotations.txt', 'w+') as f:
#     for i in range (len(id_file)):
#         # f.write("%s\n" % item)
#         f.write("%s.jpg %s\n" % (id_file[i], label[i]))
#     f.close()
#
#
# ############################ Test set    3500(7class) 3999(8class)
# path = ("/home/cezheng/HPE/emotion/dataset/AffectNet/valid_set/annotations")
# files =  sorted(glob.glob(path + '/*_exp.npy'))
# id_file = []
# label = []
# for i in range(len(files)):
#     if np.load(files[i]).astype(int)<8:
#         id_file.append(files[i][66:-8])
#         label.append(np.array(np.load(files[i])).tolist())
# print(len(files))
# print("af", len(label))
#
#
# with open('valid_annotations.txt', 'w+') as f:
#     for i in range (len(id_file)):
#         # f.write("%s\n" % item)
#         f.write("%s.jpg %s\n" % (id_file[i], label[i]))
#     f.close()