from torchvision import datasets


class RafImageFolder(datasets.ImageFolder):
    """
    RAF-DB loader for ImageFolder-style datasets.

    Expected structure:
        root/
            train/
                angry/
                disgust/
                fear/
                happy/
                neutral/
                sad/
                surprise/
            test/
                angry/
                disgust/
                fear/
                happy/
                neutral/
                sad/
                surprise/
    """

    def __init__(self, root, train=True, transform=None):
        split = "train" if train else "test"
        super().__init__(root=f"{root}/{split}", transform=transform)

    def get_labels(self):
        return [label for _, label in self.samples]
