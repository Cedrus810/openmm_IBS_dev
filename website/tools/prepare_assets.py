#!/usr/bin/env python3
"""Explicitly refresh website assets from the current, read-only project sources."""
from pathlib import Path
import hashlib
import json
import re
import shutil

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manuscript = ROOT / 'paper/AIBS_Manuscript_MainText.md'
    text = manuscript.read_text()
    records = []
    figures = SITE / 'assets/figures'
    downloads = SITE / 'assets/downloads'
    figures.mkdir(parents=True, exist_ok=True)
    downloads.mkdir(parents=True, exist_ok=True)
    for alt, link in re.findall(r'!\[([^\]]+)\]\(([^)]+)\)', text):
        match = re.match(r'Figure (\d+):', alt)
        if not match:
            continue
        number = int(match.group(1))
        source = (ROOT / 'paper' / link).resolve()
        if not source.is_relative_to(ROOT / 'paper') or not source.is_file():
            raise ValueError(f'Invalid manuscript figure: {link}')
        target = figures / f'figure-{number:02d}{source.suffix}'
        shutil.copyfile(source, target)
        records.append({'kind': 'manuscript-figure', 'figure': number, 'description': alt,
                        'source': str(source.relative_to(ROOT)),
                        'target': str(target.relative_to(SITE)), 'sha256': sha(source),
                        'status': 'local review copy; public release not yet established'})
    if len([r for r in records if r['kind'] == 'manuscript-figure']) != 13:
        raise ValueError('Expected thirteen current manuscript figures; review the mapping.')

    documents = {
        'README.md': 'README.md',
        'docs/METHODS.md': 'methods.md',
        'docs/GETTING_STARTED.md': 'getting-started.md',
        'docs/OUTPUTS_AND_RESUME.md': 'outputs-and-resume.md',
        'docs/MIGRATING_TO_A_NEW_SYSTEM.md': 'migration.md',
        'docs/TROUBLESHOOTING.md': 'troubleshooting.md',
        'environment.yml': 'environment.yml',
        'environment-ci.yml': 'environment-ci.yml',
        'LICENSE': 'LICENSE.txt',
        'NOTICE': 'NOTICE.txt',
    }
    for source_name, target_name in documents.items():
        source = ROOT / source_name
        target = downloads / target_name
        shutil.copyfile(source, target)
        records.append({'kind': 'source-document', 'source': source_name,
                        'target': str(target.relative_to(SITE)), 'sha256': sha(source),
                        'note': 'Unmodified repository document; relative links inside the download refer to the source tree.'})

    bib_source = ROOT / 'paper/AIBS_references.bib'
    bibliography = bib_source.read_text()
    keys = ['Boresch2003Restraints', 'Beutler1994SoftCore', 'Shirts2008MBAR',
            'Alibay2022FragmentOptimization', 'Lin2026IBS', 'Fukunishi2002HREX',
            'Baumann2026OpenFEBenchmark', 'Invernizzi2020OPES', 'Flyvbjerg1989Blocking',
            'Ross2020GCMC', 'Bergazin2021WaterNCMC', 'Wang2011REST2']
    entries = []
    for key in keys:
        start = re.search(r'^@\w+\{' + re.escape(key) + ',', bibliography, re.M)
        if not start:
            raise ValueError(f'Missing existing reference: {key}')
        depth = 0
        for i in range(bibliography.index('{', start.start()), len(bibliography)):
            depth += (bibliography[i] == '{') - (bibliography[i] == '}')
            if depth == 0:
                entries.append(bibliography[start.start():i + 1])
                break
    target = SITE / 'assets/references.bib'
    target.write_text('% Website subset of the existing manuscript bibliography.\n\n' + '\n\n'.join(entries) + '\n')
    records.append({'kind': 'bibliography-subset', 'source': str(bib_source.relative_to(ROOT)),
                    'source_sha256': sha(bib_source), 'target': str(target.relative_to(SITE)),
                    'sha256': sha(target), 'keys': keys})
    for name in ['mark.svg']:
        p = figures / name
        records.append({'kind': 'website-schematic', 'target': str(p.relative_to(SITE)),
                        'sha256': sha(p), 'note': 'Hand-authored SVG; not fitted data or a measured trajectory.'})
    manifest = {'review_date': '2026-11-15', 'manuscript': str(manuscript.relative_to(ROOT)),
                'manuscript_sha256': sha(manuscript), 'scope': 'local preview only',
                'assets': records}
    (SITE / 'assets/sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'Prepared {len(records)} asset records. No source files modified.')


if __name__ == '__main__':
    main()
