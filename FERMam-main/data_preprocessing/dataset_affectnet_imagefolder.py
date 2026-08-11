from torchvision import datasets

class AffectNetImageFolder(datasets.ImageFolder):
    def __init__(self, root, train=True, transform=None):
        split = "train" if train else "test"
        super().__init__(root=f"{root}/{split}", transform=transform)

    def get_labels(self):
        return [label for _, label in self.samples]
