#!/usr/bin/env python3
"""Check the built local site, resource provenance, and scientific table transfer."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import argparse
import hashlib
import json
import re

SITE = Path(__file__).resolve().parents[1]
PAGES = ['index.html', 'method.html', 'results.html', 'getting-started.html', 'reference.html', 'api.html', 'reproducibility.html']


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.links = []
        self.h1 = 0
        self.math = 0
        self.images = 0
        self.empty_alt = []
        self.text = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.ids.add(attrs['id'])
        self.h1 += tag == 'h1'
        self.math += tag == 'math'
        if tag == 'img':
            self.images += 1
            if not attrs.get('alt'):
                self.empty_alt.append(attrs.get('src'))
        if tag in {'a', 'link'} and attrs.get('href'):
            self.links.append(attrs['href'])
        if tag in {'img', 'script', 'source'} and attrs.get('src'):
            self.links.append(attrs['src'])

    def handle_data(self, text):
        self.text.append(text)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_rows(text):
    return [[c.strip() for c in line.strip().strip('|').split('|')]
            for line in text.splitlines() if line.startswith('|')]


def check(output):
    errors = []
    docs = {}
    external = set()
    local_count = 0
    for name in PAGES:
        path = output / name
        if not path.is_file():
            errors.append(f'Missing page: {name}')
            continue
        html = path.read_text()
        doc = docs[name] = Document(html)
        if doc.h1 != 1:
            errors.append(f'{name}: expected one h1, found {doc.h1}')
        if doc.empty_alt:
            errors.append(f'{name}: images without alternative text: {doc.empty_alt}')
        plain = ' '.join(doc.text)
        for forbidden in ['[PENDING:', '/home/ruigengji/', 'paper/AIBS_', 'not yet built or published']:
            if forbidden in plain:
                errors.append(f'{name}: reader-facing maintenance text {forbidden!r}')
    if set(p.name for p in output.glob('*.html')) != set(PAGES):
        errors.append('Unexpected or missing root HTML pages; review render scope.')
    for name, doc in docs.items():
        for link in doc.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                if url.scheme in {'http', 'https'}:
                    external.add(link)
                continue
            local_count += 1
            relative = unquote(url.path)
            target = ((output / relative.lstrip('/')) if relative.startswith('/') else
                      ((output / name).parent / relative)) if relative else output / name
            if target.is_dir():
                target = target / 'index.html'
            if not target.is_file():
                errors.append(f'{name}: missing target {link}')
                continue
            if url.fragment and target.suffix == '.html':
                target_name = str(target.relative_to(output))
                target_doc = docs.get(target_name)
                if target_doc is None:
                    target_doc = Document(target.read_text())
                if unquote(url.fragment) not in target_doc.ids:
                    errors.append(f'{name}: missing anchor {link}')
    if docs.get('method.html') and docs['method.html'].math < 2:
        errors.append('Method equations were not rendered into MathML.')
    for forbidden in ['assets/sources.json', 'assets/references.bib', 'README.html',
                      'CHANGELOG.html', 'CONSTRUCTION_PLAN.html', 'SITE_OPTIONS.html', 'reports', '.tools']:
        if (output / forbidden).exists():
            errors.append(f'Maintenance/source material entered output: {forbidden}')
    search_path = output / 'search.json'
    if not search_path.is_file():
        errors.append('Missing search index.')
    else:
        search_text = search_path.read_text().lower()
        for term in ['generator', 'deletion', 'resume']:
            if term not in search_text:
                errors.append(f'Search index missing term: {term}')
    manifest = json.loads((SITE / 'assets/sources.json').read_text())
    manuscript = SITE.parent / manifest['manuscript']
    if sha(manuscript) != manifest['manuscript_sha256']:
        errors.append('Manuscript changed since asset refresh; review page numbers and figures.')
    for item in manifest['assets']:
        local = SITE / item['target']
        if not local.is_file() or sha(local) != item['sha256']:
            errors.append(f'Changed or missing asset: {item["target"]}')
        if item['kind'] in {'manuscript-figure', 'source-document', 'website-schematic'}:
            rendered = output / item['target']
            if not rendered.is_file() or sha(rendered) != item['sha256']:
                errors.append(f'Built resource differs from registered asset: {item["target"]}')
        source_name = item.get('source')
        if source_name:
            source = SITE.parent / source_name
            expected = item.get('source_sha256', item['sha256'])
            if not source.is_file() or sha(source) != expected:
                errors.append(f'Source changed: {source_name}')
    original = manuscript.read_text()
    current = (SITE / 'results.md').read_text()
    norm = lambda value: value.replace('---', '—').replace('$', '')
    def table(text, ncols, first):
        return [r for r in table_rows(text) if len(r) == ncols and first(r)]
    def calibration(r):
        return r[0].startswith(('vdW, ', 'Complex leg, ', 'Binding, '))
    a, b = table(original, 5, calibration), table(current, 5, calibration)
    if len(a) != 15 or len(b) != 15 or any(
            [norm(c) for c in x] != [norm(c) for c in y] for x, y in zip(a, b)):
        errors.append('Uncertainty calibration table (Table 1) differs from the current manuscript.')
    for label in ['AIBS, 0.5 ns', 'AIBS, 2 ns', 'IBS, 0.5 ns', 'IBS, 2 ns',
                  'OpenFE', 'Published GROMACS']:
        a = next((r for r in table_rows(original) if r[0] == label and len(r) == 9), None)
        b = next((r for r in table_rows(current) if r[0] == label and len(r) == 9), None)
        if not a or not b or [norm(c) for c in a] != [norm(c) for c in b]:
            errors.append(f'Binding benchmark table differs: {label}')
    def diagnostics(r):
        return r[0].startswith(('AIBS, ', 'Online IBS', 'OpenFE, '))
    a, b = table(original, 6, diagnostics), table(current, 6, diagnostics)
    if len(a) != 5 or len(b) != 5 or any(
            [norm(c) for c in x] != [norm(c) for c in y] for x, y in zip(a, b)):
        errors.append('Deletion diagnostics table (Table 5) differs from the current manuscript.')
    def extension(r):
        return r[0].startswith(('Pilot', 'Uniform', 'Targeted'))
    a, b = table(original, 6, extension), table(current, 6, extension)
    if len(a) != 5 or len(b) != 5 or any(
            [norm(c) for c in x] != [norm(c) for c in y] for x, y in zip(a, b)):
        errors.append('Targeted vs uniform extension table (Table 6) differs from the current manuscript.')
    return {'status': 'FAIL' if errors else 'PASS', 'pages': len(docs),
            'local_link_checks': local_count,
            'mathml_equations': sum(d.math for d in docs.values()),
            'figure_assets': len([a for a in manifest['assets'] if a['kind'] == 'manuscript-figure']),
            'external_links_not_checked': sorted(external), 'errors': errors,
            'scope': 'Built HTML, local links, search index, asset provenance, manuscript table transfer; not visual or scientific validation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', default='_site')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_dir():
        raise SystemExit(f'Output directory does not exist: {output}')
    report = check(output)
    (SITE / 'reports/site-check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(bool(report['errors']))


if __name__ == '__main__':
    main()
