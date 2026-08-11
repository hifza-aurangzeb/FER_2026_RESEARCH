import warnings
warnings.filterwarnings("ignore")

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from collections import Counter

import torch
from torchvision import transforms

from data_preprocessing.dataset_raf import RafDataSet
from data_preprocessing.dataset_affectnet_imagefolder import Affectdataset
from data_preprocessing.dataset_affectnet_8class import Affectdataset_8class

from models.emotion_hyp_affect import pyramid_trans_expr
from utils import *

from sklearn.metrics import confusion_matrix, f1_score
from data_preprocessing.plot_confusion_matrix import plot_confusion_matrix


class LockedAffectNetDataset(data.Dataset):

    def __init__(self, data_root, split="val", transform=None):

        self.data_root = Path(data_root)
        self.transform = transform

        self.images = []
        self.labels = []


        split_file = self.data_root / f"{split}.txt"

        with open(split_file, "r") as f:
            lines = f.readlines()


        for line in lines:

            img_path, label = line.strip().split()

            self.images.append(
                self.data_root / img_path
            )

            self.labels.append(
                int(label)
            )


    def __len__(self):

        return len(self.images)


    def __getitem__(self, idx):

        img_path = self.images[idx]
        label = self.labels[idx]

        img = Image.open(img_path).convert("RGB")


        if self.transform:
            img = self.transform(img)


        return img, label
    
    
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset',
        type=str,
        default='affectnet_locked_7',
        help='dataset'
    )

    parser.add_argument(
        '-c',
        '--checkpoint',
        type=str,
        required=True,
        help='Pytorch checkpoint file path'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=64,
        help='Batch size.'
    )

    parser.add_argument(
        '--modeltype',
        type=str,
        default='large',
        help='small or base or large'
    )

    parser.add_argument(
        '--workers',
        default=4,
        type=int,
        help='Number of data loading workers'
    )

    parser.add_argument(
        '--gpu',
        type=str,
        default='0',
        help='GPU id'
    )

    parser.add_argument(
        '-p',
        '--plot_cm',
        action="store_true",
        help="Plot confusion matrix."
    )

    return parser.parse_args()



def test():

    args = parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    print("CUDA_VISIBLE_DEVICES:", args.gpu)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))


    # --------------------------------------------------
    # Test Transform
    # --------------------------------------------------

    data_transforms_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ])



    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    if args.dataset == "rafdb":

        datapath = './data/raf-basic/'

        num_classes = 7

        test_dataset = RafDataSet(
            datapath,
            train=False,
            transform=data_transforms_test
        )


    elif args.dataset == "affectnet_locked_7":

        datapath = '/home/hifza/Datasets/AffectNet_LOCKED'

        num_classes = 7

        test_dataset = Affectdataset_LOCKED(
            datapath,
            train=False,
            transform=data_transforms_test
        )


    elif args.dataset == "affectnet8class":

        datapath = './data/AffectNet/'

        num_classes = 8

        test_dataset = Affectdataset_8class(
            datapath,
            train=False,
            transform=data_transforms_test
        )


    else:

        raise ValueError(
            "Dataset name is not correct"
        )


    print("Dataset:", args.dataset)
    print("Test samples:", len(test_dataset))


    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = pyramid_trans_expr(
        img_size=224,
        num_classes=num_classes,
        type=args.modeltype
    )


    # --------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------

    print("\nLoading checkpoint:")
    print(args.checkpoint)


    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu"
    )


    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]


    model = load_pretrained_weights(
        model,
        checkpoint
    )


    model = model.to(device)

    model.eval()



    # --------------------------------------------------
    # DataLoader
    # --------------------------------------------------

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )



    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------

    pred_labels = []
    gt_labels = []

    correct = 0
    total = 0


    with torch.no_grad():

        for batch_i, (imgs, targets) in enumerate(test_loader):

            imgs = imgs.to(device)
            targets = targets.to(device)


            outputs, features = model(imgs)


            predicts = torch.argmax(
                outputs,
                dim=1
            )


            correct += (
                predicts == targets
            ).sum().item()

            total += targets.size(0)


            pred_labels.extend(
                predicts.cpu().numpy().tolist()
            )

            gt_labels.extend(
                targets.cpu().numpy().tolist()
            )


    acc = correct / total

    macro_f1 = f1_score(
        gt_labels,
        pred_labels,
        average='macro'
    )


    print("\n==========================")
    print("Evaluation Results")
    print("==========================")

    print(
        f"Test Accuracy : {acc:.4f}"
    )

    print(
        f"Macro F1      : {macro_f1:.4f}"
    )


    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        gt_labels,
        pred_labels
    )


    print("\nConfusion Matrix:")
    print(cm)



    if args.plot_cm:


        if args.dataset == "rafdb":

            labels_name = [
                'SU',
                'FE',
                'DI',
                'HA',
                'SA',
                'AN',
                'NE'
            ]

            title = "RAF-DB"



        elif args.dataset == "affectnet_locked_7":

            labels_name = [
                'NE',
                'HA',
                'SA',
                'SU',
                'FE',
                'DI',
                'AN'
            ]

            title = "AffectNet_LOCKED_7"



        elif args.dataset == "affectnet8class":

            labels_name = [
                'NE',
                'HA',
                'SA',
                'SU',
                'FE',
                'DI',
                'AN',
                'CO'
            ]

            title = "AffectNet_8class"



        plot_confusion_matrix(
            cm,
            labels_name,
            title,
            acc
        )



if __name__ == "__main__":

    test()