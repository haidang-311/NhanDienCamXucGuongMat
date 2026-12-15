from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset

CLASSES = ['surprise', 'fear', 'disgust', 'happiness', 'sadness', 'anger', 'neutral']
VI = ['Ngạc nhiên', 'Sợ hãi', 'Ghê sợ', 'Vui vẻ', 'Buồn', 'Tức giận', 'Trung tính']
SIZE = 100

class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = [3, 32, 64, 128, 256]
        for cin, cout in zip(channels, channels[1:]):
            blocks += [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((2, 2)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(.4), nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 7))

    def forward(self, x):
        return self.classifier(self.features(x))

def preprocess(image, augment=False):
    image = image.convert('RGB').resize((SIZE, SIZE))
    if augment:
        if random.random() < .5:
            image = ImageOps.mirror(image)
        image = image.rotate(random.uniform(-10, 10), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).sub(.5).div(.5)

def read_records(root):
    root = Path(root)
    labels = root / 'EmoLabel' / 'list_patition_label.txt'
    if not labels.exists():
        raise FileNotFoundError(f'Thieu {labels}. --data phai tro vao thu muc basic.')
    records = []
    seen = set()
    for line in labels.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        name, label = line.split()
        if name in seen or Path(name).name != name:
            raise ValueError(f'Ten anh trung/khong hop le: {name}')
        seen.add(name)
        target = int(label) - 1
        if not 0 <= target < 7:
            raise ValueError(f'Nhan ngoai 1..7: {line}')
        split = name.split('_')[0]
        if split not in ('train', 'test'):
            raise ValueError(f'Sai split: {name}')
        path = root / 'Image' / 'aligned' / (Path(name).stem + '_aligned.jpg')
        if not path.is_file():
            raise FileNotFoundError(f'Thieu anh: {path}')
        records.append((str(path), target, split))
    if not records:
        raise ValueError('File nhan rong')
    return records

class Faces(Dataset):
    def __init__(self, records, augment=False):
        self.records, self.augment = records, augment
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        path, label, _ = self.records[index]
        with Image.open(path) as image:
            x = preprocess(image, self.augment)
        return x, label

def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('classes') != CLASSES or checkpoint.get('image_size') != SIZE:
        raise ValueError('Checkpoint khong dung kien truc/thu tu nhan cua du an.')
    model = EmotionCNN()
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint
