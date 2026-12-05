"""Convert the authors' Keras DE-GAN binarization weights to a PyTorch state dict.

    uv run --with h5py bleed/learned/convert_weights.py path/to/binarization_generator_weights.h5

The .h5 comes from the weights archive linked in github.com/dali92002/DE-GAN
(Google Drive id 1J_t-TzR2rxp94SzfPoeuJniSFLfY3HM-; academic research use only).
h5py is needed for this one step only, so it is not a project dependency.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degan import WEIGHTS, Generator, load_keras_h5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('h5', type=Path)
    parser.add_argument('--output', type=Path, default=WEIGHTS / 'degan_official_binarization.pt')
    args = parser.parse_args()
    generator = load_keras_h5(Generator(biggest_layer=1024), args.h5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), args.output)
    print(f'Wrote {args.output} ({sum(p.numel() for p in generator.parameters()):,} parameters)')


if __name__ == '__main__':
    main()
