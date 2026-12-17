"""Shared metadata-only RAPID tool recovery for the selected station workspace.
Does not import MotionPlanner, CAD, or FCL during the source catalog stage.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re

@lru_cache(maxsize=16)
def _source_lines(path, expected_sha256, mtime_ns, size):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError('RAPID source hash differs while resolving MoveL tool metadata.')
    return data.decode('utf-8-sig', errors='replace').splitlines()

def _source_program_path(segment, source, workspace):
    root = Path(workspace).resolve()
    expected = segment.get('source_sha256')
    if not isinstance(expected, str) or re.fullmatch('[0-9a-f]{64}', expected) is None:
        raise ValueError('MoveL tool metadata requires the registered RAPID source SHA256.')

    def bound_path(relative):
        if not isinstance(relative, str) or not relative.strip():
            raise ValueError('RAPID source program path must be relative to the selected workspace.')
        relative = relative.replace('\\', '/')
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or re.match(r'^[A-Za-z]:', relative) or not path.is_relative_to(root):
            raise ValueError('RAPID source program path escapes the selected workspace.')
        return path

    explicit = segment.get('source_program_path')
    if explicit is not None:
        path = bound_path(explicit)
        if not path.is_file():
            raise ValueError('Registered RAPID source program is missing: ' + explicit)
        return path
    source_file = segment.get('source_file', '')
    if not isinstance(source_file, str):
        raise ValueError('MoveL tool metadata requires a registered RAPID source_file.')
    name = Path(source_file.replace('\\', '/')).name.casefold()
    candidates = [record['path'] for robot in source.get('robots', [])
        if isinstance((record := robot.get('rapid_module')), dict)
        and record.get('sha256') == expected
        and isinstance(record.get('path'), str)
        and Path(record['path'].replace('\\', '/')).name.casefold() == name]
    if source_file:
        candidates.append(source_file)
    overlay = source.get('assets', {}).get('glue_overlay')
    if overlay:
        candidates.append(str(Path(overlay['path']).parent / source_file))
    for relative in candidates:
        path = bound_path(relative)
        if path.is_file():
            return path
    raise ValueError('Missing registered RAPID program for MoveL tool metadata: ' + source_file
        + '; provide source_program_path relative to the selected workspace and its source_sha256.')

def normalized_interval(segment, source, workspace):
    """Recover omitted MoveL tool fields from the actual signed RAPID line."""
    missing = [(i, n) for i, n in enumerate(segment['nodes']) if n.get('tool_symbol') is None]
    if not missing:
        return (segment, [])
    path = _source_program_path(segment, source, workspace)
    stat = path.stat()
    lines = _source_lines(str(path), segment['source_sha256'], stat.st_mtime_ns, stat.st_size)
    nodes, recovered = (list(segment['nodes']), [])
    pattern = re.compile('^\\s*MoveL\\s+([A-Za-z_]\\w*)\\s*,\\s*[^,]+,\\s*[^,]+,\\s*([A-Za-z_]\\w*)\\s*(?:\\\\|;)')
    for index, node in missing:
        line = node.get('line', 0)
        if node.get('operation') != 'MoveL' or not 1 <= line <= len(lines):
            raise ValueError('Only explicit source MoveL tool metadata can be recovered.')
        found = pattern.match(lines[line - 1].split('!', 1)[0])
        if found is None or found[1].lower() != node['target_name'].lower():
            raise ValueError('MoveL target does not match its signed original source line.')
        nodes[index] = {**node, 'tool_symbol': found[2]}
        recovered.append({'node_index': index, 'line': line, 'tool_symbol': found[2], 'source_file': segment['source_file'], 'source_sha256': segment['source_sha256']})
    return ({**segment, 'nodes': nodes}, recovered)
