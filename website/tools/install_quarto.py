#!/usr/bin/env python3
"""Install the pinned official Linux x86_64 Quarto package in website/.tools."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import platform
import shutil
import tarfile
import tempfile

VERSION = '1.10.20'
SHA256 = 'c43fc13454337b7ca73ee78371228e1554679053b856a4ff07f068f2c36a5202'
URL = f'https://github.com/quarto-dev/quarto-cli/releases/download/v{VERSION}/quarto-{VERSION}-linux-amd64.tar.gz'
SITE = Path(__file__).resolve().parents[1]


def main():
    if platform.system() != 'Linux' or platform.machine() not in {'x86_64', 'AMD64'}:
        raise SystemExit('This installer is pinned for Linux x86_64. Install Quarto for your platform and set QUARTO_BIN instead.')
    target = SITE / '.tools'
    binary = target / f'quarto-{VERSION}/bin/quarto'
    if binary.is_file():
        print(f'Already installed: {binary}')
        return
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='aibs-quarto-') as temp:
        archive = Path(temp) / 'quarto.tar.gz'
        with urlopen(URL, timeout=60) as response, archive.open('wb') as out:
            shutil.copyfileobj(response, out)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != SHA256:
            raise SystemExit(f'Archive checksum mismatch: {digest}')
        with tarfile.open(archive) as t:
            t.extractall(target, filter='data')
    print(f'Installed Quarto {VERSION}: {binary}')


if __name__ == '__main__':
    main()
