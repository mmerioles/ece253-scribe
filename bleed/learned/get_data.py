"""Download the public data for the learned bleed branch into bleed/learned/data/raw (gitignored).

    uv run bleed/learned/get_data.py

DIBCO / H-DIBCO 2009, 2010, 2016, 2017, 2018, 2019-A from the organisers' pages
(training and validation for binarisation), the IAM training lines from the
Teklia/IAM-line mirror on Hugging Face (stroke shapes), and the Rowley-Brooke
bleed-through database from Irish Script on Screen (evaluation only). Archives are unpacked with
bsdtar (ships with macOS and Windows 10+; `libarchive-tools` on Debian/Ubuntu).
"""
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / 'data' / 'raw'
OLD = 'https://users.iit.demokritos.gr/~bgat'
NEW = 'https://vc.ee.duth.gr'
FILES = {
    'BleedThroughDatabase.zip': 'https://www.isos.dias.ie/static/sigmedia/images/BleedThroughDatabase.zip',
    'd09_hw.rar': f'{OLD}/DIBCO2009/benchmark/DIBC02009_Test_images-handwritten.rar',
    'd09_pr.rar': f'{OLD}/DIBCO2009/benchmark/DIBCO2009_Test_images-printed.rar',
    'd09_hw_gt.rar': f'{OLD}/DIBCO2009/benchmark/DIBCO2009-GT-Test-images_handwritten.rar',
    'd09_pr_gt.rar': f'{OLD}/DIBCO2009/benchmark/DIBCO2009-GT-Test-images_printed.rar',
    'd10.rar': f'{OLD}/H-DIBCO2010/benchmark/H_DIBCO2010_test_images.rar',
    'd10_gt.rar': f'{OLD}/H-DIBCO2010/benchmark/H_DIBCO2010_GT.rar',
    'd16.zip': f'{NEW}/h-dibco2016/benchmark/DIBCO2016_dataset-original.zip',
    'd16_gt.zip': f'{NEW}/h-dibco2016/benchmark/DIBCO2016_dataset-GT.zip',
    'd17.7z': f'{NEW}/dibco2017/benchmark/DIBCO2017_Dataset.7z',
    'd17_gt.7z': f'{NEW}/dibco2017/benchmark/DIBCO2017_GT.7z',
    'd18.zip': f'{NEW}/h-dibco2018/benchmark/dibco2018_Dataset.zip',
    'd18_gt.zip': f'{NEW}/h-dibco2018/benchmark/dibco2018-GT.zip',
    'd19a.zip': f'{NEW}/dibco2019/benchmark/dibco2019_dataset_trackA.zip',
    'd19a_gt.zip': f'{NEW}/dibco2019/benchmark/dibco2019_gt_trackA.zip',
}
# IAM training lines (stroke shapes for synth.py); then run prepare_iam.py once.
IAM = 'https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/train.parquet'


def fetch(url, target):
    if not target.exists():
        print(f'downloading {target.name}', flush=True)
        request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(request, timeout=300) as response, target.open('wb') as f:
            shutil.copyfileobj(response, f)


def main():
    if not shutil.which('bsdtar'):
        sys.exit('bsdtar not found; install libarchive tools.')
    (RAW / 'iam').mkdir(parents=True, exist_ok=True)
    fetch(IAM, RAW / 'iam' / 'train.parquet')
    for name, url in FILES.items():
        archive, folder = RAW / name, RAW / f"x_{name.rsplit('.', 1)[0]}"
        fetch(url, archive)
        if not folder.exists():
            folder.mkdir()
            subprocess.run(['bsdtar', '-xf', str(archive), '-C', str(folder)], check=True)
    print(f'Data ready in {RAW}')


if __name__ == '__main__':
    main()
