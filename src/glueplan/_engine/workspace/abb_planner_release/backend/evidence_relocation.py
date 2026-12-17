"""Explicit relocation of immutable evidence; review-only, not a deployed loader.

The caller pins both the declaration SHA and the original source root. No
directory searching, path rewriting inside evidence, or basename fallback is
allowed. Relative references retain root-relative, SHA-checked resolution.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PureWindowsPath


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def checked_path(value):
    require(isinstance(value, str) and bool(value) and '\0' not in value,
            'Missing or invalid evidence path')
    require('://' not in value and not value.startswith(('\\\\', '//')),
            'URLs and UNC evidence paths are not admitted')
    # Inspect before normalization: traversal is rejected even if it returns
    # inside the declared root, rather than silently repairing the input.
    raw = value.replace('\\', '/').split('/')
    require(not any(part in ('.', '..') for part in raw), 'Traversal path rejected')
    p = PureWindowsPath(value)
    require(not p.drive or p.is_absolute(), 'Drive-relative path rejected')
    require(not p.root or p.is_absolute(), 'Root-relative path rejected')
    for part in p.parts[1:] if p.is_absolute() else p.parts:
        require(':' not in part, 'Alternate data stream or invalid path rejected')
    return p


class EvidenceRelocator:
    def __init__(self, artifact_root, manifest_path, *, expected_manifest_sha256,
                 expected_source_root):
        self.root = Path(artifact_root).resolve(strict=True)
        require(self.root.is_dir(), 'Artifact root is not a directory')
        manifest_path = Path(manifest_path).resolve(strict=True)
        require(manifest_path.is_relative_to(self.root), 'Declaration outside artifact root')
        require(digest(manifest_path) == expected_manifest_sha256,
                'Relocation declaration SHA mismatch')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        require(manifest.get('schema') == 'explicit_evidence_prefix_relocation/v1',
                'Unsupported relocation declaration')
        self.source = checked_path(manifest['source_root'])
        require(self.source.is_absolute() and
                self.source == checked_path(expected_source_root),
                'Source prefix is not the caller-approved original root')
        require(Path(manifest['destination_root']).resolve(strict=True) == self.root,
                'Declaration destination differs from the actual artifact root')
        self.inventory = {}
        for item in manifest['relocated_artifacts']:
            rel = checked_path(item['relative_path'])
            require(not rel.is_absolute(), 'Inventory entry must be relative')
            key = rel.as_posix().casefold()
            require(key not in self.inventory, 'Duplicate relocation inventory path')
            require(len(item['sha256']) == 64 and
                    all(x in '0123456789abcdef' for x in item['sha256']), 'Invalid SHA')
            self.inventory[key] = item['sha256']
        self.declaration_sha256 = expected_manifest_sha256

    def resolve(self, reference):
        require(isinstance(reference, dict), 'Evidence reference must contain path and SHA')
        path = checked_path(reference['path'])
        sha = reference['sha256']
        if path.is_absolute():
            require(path.is_relative_to(self.source), 'Absolute evidence path outside declared prefix')
            path = path.relative_to(self.source)
            key = path.as_posix().casefold()
            require(self.inventory.get(key) == sha, 'Absolute relocation not inventoried with this SHA')
        # Physical canonicalization rejects symlink/junction escapes as well as
        # lexical traversal; it never tries the original location on failure.
        target = (self.root / Path(*path.parts)).resolve(strict=True)
        require(target.is_relative_to(self.root) and target.is_file(),
                'Evidence escapes artifact root or is not a regular file')
        require(digest(target) == sha, 'Relocated evidence SHA mismatch')
        return target
