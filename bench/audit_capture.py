"""Audit a saved greedy capture without importing the producer."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import sys
import zipfile

import numpy as np

VOCAB = 200058
# Independent constants so an accidental producer change cannot bless its own map.
INK = dict(output_vocabulary="INK-8859-1", output_rows=104530,
           output_ids_sha256="c7b2e480f7b471ca35d1787da208fef55041060da36ff0f55de6c10e5773105f")
FIELDS = set('request step position prefix_sha256 settings seed uniform token retained intervention readout'.split())


class Invalid(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON field')
    return obj


def array(z, name, shape, dtype):
    # Only the producer's uncompressed NPY 1.0 members. Bound before allocating.
    info = z.getinfo(name + '.npy')
    require(info.compress_type == zipfile.ZIP_STORED and info.file_size <= 820000,
            'unsupported member encoding or size')
    data = io.BytesIO(z.read(info))
    fmt = np.lib.format
    require(fmt.read_magic(data) == (1, 0), 'unsupported NPY version')
    actual, fortran, dt = fmt.read_array_header_1_0(data)
    valid = dt == dtype if dtype else dt.kind == 'U' and 0 < dt.itemsize <= 65536
    require(valid and actual == shape and not fortran, name + ' dtype or shape')
    # No pickle loader, even for metadata. Reject trailing or truncated data.
    return np.frombuffer(data.read(), dtype=dt).reshape(shape)


def check_axis(meta):
    require(type(meta) is dict and all(meta.pop(k, None) == v for k, v in INK.items()),
            'invalid output vocabulary')


def decision(path, axis=None):
    with zipfile.ZipFile(path) as z:
        require(sorted(z.namelist()) == ['logits.npy', 'meta.npy', 'passes_bf16.npy'],
                'unexpected NPZ members')
        meta = json.loads(array(z, 'meta', (), None).item(), object_pairs_hook=unique)
        states = array(z, 'passes_bf16', (3, 2304), '<u2')
        if axis is not None:
            check_axis(meta)
        logits = array(z, 'logits', (len(axis) if axis is not None else VOCAB,), '<f4')
    require(not np.any((states & 0x7f80) == 0x7f80), 'nonfinite BF16')
    require(np.isfinite(logits).all(), 'nonfinite logits')
    winner = int(np.argmax(logits))
    require(type(meta) is dict and meta.keys() in (
        FIELDS, FIELDS | {'head_dtype'}, FIELDS | {'head_dtype', 'tensor_prefill'},
        FIELDS | {'head_dtype', 'tensor_prefill', 'nvfp4_prefill'}), 'metadata fields')
    if 'nvfp4_prefill' in meta:
        require(meta['nvfp4_prefill'] is True, 'invalid NVFP4 prefill marker')
    if 'tensor_prefill' in meta:
        require(meta['tensor_prefill'] is True, 'invalid tensor prefill marker')
    if 'head_dtype' in meta:
        require(meta['head_dtype'] in ('bfloat16', 'float32'), 'invalid head dtype')
    token = winner if axis is None else int(axis[winner])
    require(type(meta['token']) is int and meta['token'] == token, 'greedy argmax mismatch')
    return meta, int(np.count_nonzero(logits == logits[winner]) > 1)


def identity(m):
    s = m['settings']
    require(type(s) is dict and s.keys() == {'temperature', 'top_p'}, 'unsupported settings')
    require(type(s['temperature']) in (int, float) and s['temperature'] == 0,
            'unsupported sampler: greedy only')
    require(type(s['top_p']) in (int, float) and 0 < s['top_p'] <= 1, 'invalid top_p')
    require(m['readout'] in ('cuda', 'eager'), 'unsupported readout')
    require(type(m['intervention']) is str and m['intervention'].strip(), 'invalid intervention')
    require(type(m['request']) is int and 0 <= m['request'] < 2**64, 'invalid request')
    require(type(m['seed']) is int, 'invalid seed')
    return s, m['seed'], m['request'], m['readout'], m['intervention']


def audit(folder, ids, steps=None):
    require(0 < len(ids) < 65536 and all(type(t) is int and 0 <= t < VOCAB for t in ids),
            'invalid prompt IDs')
    receipt = folder / 'complete.json'
    require(receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size <= 4096,
            'missing or invalid completion receipt')
    summary = json.loads(receipt.read_text(encoding='utf-8'), object_pairs_hook=unique)
    n = summary.get('steps') if type(summary) is dict else None
    require(type(n) is int and 1 <= n <= 65536 - len(ids), 'invalid step count')
    axis = None
    if not INK.keys().isdisjoint(summary):
        check_axis(summary)
        table = folder / 'output_ids.i32'
        require(table.is_file() and not table.is_symlink() and table.stat().st_size == INK['output_rows']*4,
                'missing or invalid output ID table')
        data = table.read_bytes()
        require(hashlib.sha256(data).hexdigest() == INK['output_ids_sha256'], 'output ID table mismatch')
        axis = np.frombuffer(data, '<u4')
    source = None
    head_dtype = None  # Legacy receipts do not assert precision.
    tensor_prefill = None
    nvfp4_prefill = None
    if 'source' in summary:
        source = summary.pop('source')
        fields = {'backend', 'checkpoint', 'requested_steps', 'records_sha256'}
        require(type(source) is dict and source.keys() in (
                    fields, fields | {'head_dtype'}, fields | {'head_dtype', 'tensor_prefill'},
                    fields | {'head_dtype', 'tensor_prefill', 'nvfp4_prefill'}),
                'invalid provenance')
        if 'nvfp4_prefill' in source:
            nvfp4_prefill = source['nvfp4_prefill']
            require(nvfp4_prefill is True, 'invalid NVFP4 prefill provenance')
        if 'tensor_prefill' in source:
            tensor_prefill = source['tensor_prefill']
            require(tensor_prefill is True, 'invalid tensor prefill provenance')
        require(source['backend'] in ('native','reference'), 'invalid backend')
        if 'head_dtype' in source:
            head_dtype = source['head_dtype']
            require(source['backend'] == 'native' and head_dtype in ('bfloat16', 'float32'),
                    'invalid head dtype provenance')
        require(type(source['checkpoint']) is str and len(source['checkpoint']) == 64
                and all(c in '0123456789abcdef' for c in source['checkpoint']), 'checkpoint digest')
        require(type(source['requested_steps']) is int and
                steps in (None, source['requested_steps']), 'requested steps differ')
        steps = source['requested_steps']
    if steps is not None:
        require(n <= steps <= 65536 - len(ids), 'invalid requested limit or excess rows')
    require(sum(1 for _ in folder.iterdir()) == n + 1 + (axis is not None), 'missing, extra or partial files')
    prefix = hashlib.sha256(struct.pack(f'<{len(ids)}I', *ids))
    output = hashlib.sha256()
    files = hashlib.sha256()
    ties = 0
    for i in range(n):
        path = folder / f'{i:05d}.npz'
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 900000,
                f'step {i}: missing or invalid file')
        try:
            if source:
                with path.open('rb') as src:
                    files.update(hashlib.file_digest(src, 'sha256').digest())
            m, tied = decision(path, axis)
            require(axis is None or m['readout'] == 'cuda', 'invalid INK-8859-1 readout')
            require(m.get('head_dtype') == head_dtype, 'head dtype differs from receipt')
            require(m.get('tensor_prefill') is tensor_prefill, 'tensor prefill differs from receipt')
            require(m.get('nvfp4_prefill') is nvfp4_prefill, 'NVFP4 prefill differs from receipt')
            if source and source['backend'] == 'native':
                require(m['readout'] == 'cuda', 'native run with non-native readout')
            key = identity(m)
            if i == 0:
                initial = key
                rng = random.Random(m['seed'])
            require(key == initial, 'changed run identity')
            for field, expected in [('step', i), ('position', len(ids)+i-1), ('retained', 1)]:
                require(type(m[field]) is int and m[field] == expected, 'invalid ' + field)
            require(m['prefix_sha256'] == prefix.hexdigest(), 'wrong prefix')
            require(type(m['uniform']) is float and m['uniform'] == rng.random(), 'wrong uniform')
            stopped = m['token'] in (200006, 199999)
            require(i == n-1 or not stopped, 'row after stop')
        except Invalid as exc:
            raise Invalid(f'step {i}: {exc}') from None
        except Exception:
            raise Invalid(f'step {i}: unreadable decision') from None
        token = struct.pack('<I', m['token'])
        prefix.update(token)
        output.update(token)
        ties += tied
    require(steps is None or n == steps or stopped, 'short capture without stop')
    require(not source or files.hexdigest() == source['records_sha256'], 'record hash mismatch')
    require(summary == dict(steps=n, output_sha256=output.hexdigest(),
                            final_prefix_sha256=prefix.hexdigest()), 'completion receipt mismatch')
    result = dict(steps=n, tied_steps=ties)
    if axis is not None:
        result.update(INK)
    if head_dtype is not None:
        result['head_dtype'] = head_dtype
    if tensor_prefill:
        result['tensor_prefill'] = True
    if nvfp4_prefill:
        result['nvfp4_prefill'] = True
    return result


class Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error('invalid arguments; see --help')  # Never echo IDs.


def main():
    parser = Parser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, help='original generation limit')
    parser.add_argument('--ids', nargs='+', required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.folder, list(map(int, args.ids)), args.steps)))
        return 0
    except Invalid as exc:
        print('audit failed:', exc, file=sys.stderr)
    except Exception:
        print('audit failed: invalid IDs, directory or receipt', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
