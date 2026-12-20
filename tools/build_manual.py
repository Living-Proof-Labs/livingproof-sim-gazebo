# SPDX-License-Identifier: Apache-2.0
"""Stage and verify the existing manual, without importing native Gazebo."""
import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import unquote, urlsplit

from manual_release import hashes, validate

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/docs-source'
SITE = ROOT / 'artifacts/manual'
REPO = 'https://github.com/Living-Proof-Labs/livingproof-sim-gazebo'


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = set()
        self.link_refs = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        for key in ('href', 'src'):
            if key in attrs:
                self.link_refs.append((tag, key, attrs[key]))


OVERLAY_LINKS = {
    'index.html': frozenset({'scenarios/'}),
}


def check_site():
    site_root = SITE.resolve()
    pages = {p.resolve(): Page(p.read_text()) for p in SITE.rglob('*.html')}
    for path, page in pages.items():
        text = path.read_text()
        rel_page = path.relative_to(site_root).as_posix()
        allowed_overlays = OVERLAY_LINKS.get(rel_page, frozenset())
        if 'assets/brand.css' not in text or 'data-md-color-primary="indigo"' in text:
            raise SystemExit(f'Missing shared brand or stock palette: {path}')
        for tag, key, link in page.link_refs:
            url = urlsplit(link)
            if url.scheme or url.netloc or link.startswith('/'):
                continue
            if tag == 'a' and key == 'href' and link in allowed_overlays:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= 'index.html'
            if not target.exists():
                raise SystemExit(f'Broken local link: {path.name}: {link}')
            if url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                raise SystemExit(f'Broken fragment: {path.name}: {link}')
    print(f'Checked brand, local links and fragments in {len(pages)} HTML pages')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, help='Exact published immutable release metadata')
    args = parser.parse_args()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    release_identity = {'channel': 'development'}
    if args.release:
        release = json.loads(args.release.read_text())
        tag = release.get('tag_name', '')
        release_identity = validate(release, tag, tag.removeprefix('v'), commit)
    staged = Path(os.environ.get('DOCS_BRAND_CSS') or (ROOT / 'artifacts/docs-brand.css'))
    if not staged.is_file():
        raise SystemExit(f'Missing staged brand.css at {staged}; set DOCS_BRAND_CSS')
    brand = staged.read_bytes()
    if not brand.strip():
        raise SystemExit(f'Staged brand.css at {staged} is empty')
    shutil.rmtree(SOURCE, ignore_errors=True)
    shutil.copytree(ROOT / 'docs', SOURCE)
    (SOURCE / 'assets').mkdir(exist_ok=True)
    (SOURCE / 'assets/brand.css').write_bytes(brand)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    identity = {'repository': REPO, 'commit': commit, 'dirty': dirty, **release_identity}
    label = release_identity.get('tag', 'development')
    description = ('This manual describes the exact immutable stable release.' if args.release else
                   'This manual describes the checked-out development source, not a stable package release.')
    (SOURCE / 'build.json').write_text(json.dumps(identity, indent=2) + '\n')
    (SOURCE / 'version.md').write_text(
        '# Version and source\n\n'
        f'Docs: {label} · [{commit[:12]}]({REPO}/tree/{commit}).\n\n'
        f'Full source revision: `{commit}`. Working tree modified: `{dirty}`.\n\n'
        f'{description}\n'
        'Supported native context: Ubuntu 24.04 (amd64 and arm64), Gazebo Harmonic / Sim 8.\n\n'
        f'[Machine-readable identity](build.json) · [Source tags]({REPO}/tags).\n\n'
        'Historical rendered manuals are not maintained; use source tags for earlier revisions.\n'
        'Package provenance and native engine versions are reported by `livingproof-sim-gazebo --version`.\n\n'
        '[Verification scope](verification.md) · [Contribute, help and license](contribute.md).\n'
    )
    subprocess.run(['zensical', 'build', '--clean'], cwd=ROOT, check=True)
    check_site()
    (ROOT / 'artifacts/manual-sha256.json').write_text(json.dumps(hashes(SITE), indent=2) + '\n')


if __name__ == '__main__':
    main()
