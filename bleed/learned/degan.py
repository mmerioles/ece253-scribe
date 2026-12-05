"""DE-GAN (Souibgui & Kessentini, TPAMI 2022) in PyTorch: networks, weights, tiled inference.

Layer-for-layer port of the authors' Keras code (github.com/dali92002/DE-GAN,
models/models.py). Images are grayscale floats in [0, 1] with paper = 1, ink = 0.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'weights'
PATCH = 256
OFFICIAL_THRESHOLD = 0.95  # enhance.py: output > 0.95 is paper


def device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Up(nn.Module):
    """Keras UpSampling2D(2) + Conv2D(k=2, padding='same') + ReLU.

    TensorFlow 'same' padding for an even kernel pads only bottom/right."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 2)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return F.relu(self.conv(F.pad(x, (0, 1, 0, 1))))


def double(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class Generator(nn.Module):
    """U-Net generator. biggest_layer=1024 is what the official binarization weights use."""

    def __init__(self, biggest_layer=1024):
        super().__init__()
        b = biggest_layer
        # Attribute order below is the Keras layer-creation order; load_keras_h5 relies on it.
        self.conv1 = double(1, 64)
        self.conv2 = double(64, 128)
        self.conv3 = double(128, 256)
        self.conv4 = double(256, b // 2)
        self.conv5 = double(b // 2, b)
        self.up6 = Up(b, 512)
        self.conv6 = double(b // 2 + 512, 512)
        self.up7 = Up(512, 256)
        self.conv7 = double(512, 256)
        self.up8 = Up(256, 128)
        self.conv8 = double(256, 128)
        self.up9 = Up(128, 64)
        self.conv9 = double(128, 64)
        self.conv9b = nn.Conv2d(64, 2, 3, padding=1)
        self.conv10 = nn.Conv2d(2, 1, 1)
        self.drop = nn.Dropout(0.5)

    def forward(self, x, logits=False):
        c1 = self.conv1(x)
        c2 = self.conv2(F.max_pool2d(c1, 2))
        c3 = self.conv3(F.max_pool2d(c2, 2))
        d4 = self.drop(self.conv4(F.max_pool2d(c3, 2)))
        d5 = self.drop(self.conv5(F.max_pool2d(d4, 2)))
        x = self.conv6(torch.cat([d4, self.up6(d5)], 1))
        x = self.conv7(torch.cat([c3, self.up7(x)], 1))
        x = self.conv8(torch.cat([c2, self.up8(x)], 1))
        x = self.conv9(torch.cat([c1, self.up9(x)], 1))
        x = self.conv10(F.relu(self.conv9b(x)))
        return x if logits else torch.sigmoid(x)

    def convs(self):
        return [m for m in self.modules() if isinstance(m, nn.Conv2d)]


class Discriminator(nn.Module):
    """Patch discriminator on (image, condition): 256x256 -> 16x16 validity map.

    Keras BatchNormalization(momentum=0.8) keeps 0.8 of the running average, which
    is momentum=0.2 in PyTorch; Keras epsilon is 1e-3. Padding 1 gives the same
    output sizes as 'same' (TF pads stride-2 k=4 as (1, 1) too)."""

    def __init__(self, df=64):
        super().__init__()

        def layer(cin, cout, bn=True):
            mods = [nn.Conv2d(cin, cout, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)]
            if bn:
                mods.append(nn.BatchNorm2d(cout, eps=1e-3, momentum=0.2))
            return mods

        self.body = nn.Sequential(*layer(2, df, bn=False), *layer(df, df * 2),
                                  *layer(df * 2, df * 4), *layer(df * 4, df * 4))
        self.out = nn.Conv2d(df * 4, 1, 4)

    def forward(self, image, condition):
        x = self.body(torch.cat([image, condition], 1))
        # 'same' for k=4, stride 1: pad 1 before, 2 after.
        return torch.sigmoid(self.out(F.pad(x, (1, 2, 1, 2))))


def load_keras_h5(generator, path):
    """Copy the authors' Keras generator weights (HWIO kernels) into the PyTorch port."""
    import h5py

    with h5py.File(path, 'r') as f:
        root = f['model_weights'] if 'model_weights' in f else f
        names = [n.decode() if isinstance(n, bytes) else n for n in root.attrs['layer_names']]
        pairs = []
        for name in names:
            group = root[name]
            found = {}
            group.visititems(lambda key, obj: found.__setitem__(key.split('/')[-1].split(':')[0], np.array(obj))
                             if isinstance(obj, h5py.Dataset) else None)
            if 'kernel' in found:
                pairs.append((name, found['kernel'], found['bias']))
    # Keras auto-names are conv2d_<n>; creation order is the numeric order.
    pairs.sort(key=lambda item: int(item[0].rsplit('_', 1)[1]) if item[0].rsplit('_', 1)[-1].isdigit() else 0)
    convs = generator.convs()
    if len(pairs) != len(convs):
        raise ValueError(f'{len(pairs)} Keras conv layers for {len(convs)} PyTorch convs')
    with torch.no_grad():
        for conv, (name, kernel, bias) in zip(convs, pairs):
            weight = torch.from_numpy(kernel).permute(3, 2, 0, 1)
            if weight.shape != conv.weight.shape:
                raise ValueError(f'{name}: {tuple(weight.shape)} does not fit {tuple(conv.weight.shape)}')
            conv.weight.copy_(weight)
            conv.bias.copy_(torch.from_numpy(bias))
    return generator


def load_generator(path, dev=None):
    dev = dev or device()
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = state.get('generator', state)
    generator = Generator(biggest_layer=state['conv5.0.weight'].shape[0])
    generator.load_state_dict(state)
    return generator.to(dev).eval()


def _ramp(size, overlap):
    w = np.ones(size, np.float32)
    if overlap:
        edge = (np.arange(overlap, dtype=np.float32) + 1) / (overlap + 1)
        w[:overlap], w[-overlap:] = edge, edge[::-1]
    return w


@torch.no_grad()
def enhance(generator, gray, overlap=32, batch=8):
    """Run the generator over a whole grayscale image; returns P(paper) in [0, 1].

    overlap=0 is the authors' procedure: pad with white to a multiple of 256, cut
    disjoint 256x256 tiles, paste. overlap>0 blends neighbouring tiles linearly,
    which removes seams at tile borders (our change; the network is unchanged)."""
    dev = next(generator.parameters()).device
    gray = np.asarray(gray, np.float32)
    h, w = gray.shape
    step = PATCH - overlap
    ny, nx = max(1, -(-(h - overlap) // step)), max(1, -(-(w - overlap) // step))
    H, W = ny * step + overlap, nx * step + overlap
    padded = np.ones((H, W), np.float32)
    padded[:h, :w] = gray
    out = np.zeros((H, W), np.float32)
    norm = np.zeros((H, W), np.float32)
    weight = np.outer(_ramp(PATCH, overlap), _ramp(PATCH, overlap))
    corners = [(y * step, x * step) for y in range(ny) for x in range(nx)]
    for i in range(0, len(corners), batch):
        chunk = corners[i:i + batch]
        tiles = np.stack([padded[y:y + PATCH, x:x + PATCH] for y, x in chunk])[:, None]
        pred = generator(torch.from_numpy(tiles).to(dev)).cpu().numpy()[:, 0]
        for (y, x), p in zip(chunk, pred):
            out[y:y + PATCH, x:x + PATCH] += p * weight
            norm[y:y + PATCH, x:x + PATCH] += weight
    return (out / norm)[:h, :w]


def binarize(probability, threshold=OFFICIAL_THRESHOLD):
    """uint8 image: 255 paper, 0 ink."""
    return (np.asarray(probability) > threshold).astype(np.uint8) * 255
