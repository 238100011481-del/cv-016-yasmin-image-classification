"""Download and extract a dataset archive from a URL supplied by the user.

No dataset URL is hard-coded because the supplied result CSVs do not identify
an official dataset source. Use only a dataset URL you are authorized to use.
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True, help='Direct URL to a ZIP archive')
    parser.add_argument('--output', default='data/dataset.zip')
    parser.add_argument('--extract-to', default='data/raw')
    args = parser.parse_args()

    archive = Path(args.output)
    archive.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading archive to {archive} ...')
    request = urllib.request.Request(args.url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request) as response, archive.open('wb') as target:
        shutil.copyfileobj(response, target)

    destination = Path(args.extract_to)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        # Reject paths that would escape the destination directory.
        root = destination.resolve()
        for member in zipped.infolist():
            resolved = (destination / member.filename).resolve()
            if root not in resolved.parents and resolved != root:
                raise ValueError(f'Unsafe archive path: {member.filename}')
        zipped.extractall(destination)
    print(f'Extracted dataset to {destination}')
    print('Arrange files as data/raw/<class-name>/<image-file> if needed.')


if __name__ == '__main__':
    main()
