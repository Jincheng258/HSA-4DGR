"""CPU reference implementation of the T55 bitstream."""
import json, hashlib, argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_LZMA
import numpy as np

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rank_scores(upper, proxy, value):
    """Blend proxy ranks with ranks of observed post-occlusion alpha mass."""
    upper, proxy, value = [np.ravel(a) for a in (upper, proxy, value)]
    kept = np.flatnonzero(upper >= 0.0037)
    ranks = np.zeros(len(upper), dtype=np.float32)
    rank = kept[np.argsort(proxy[kept], kind='stable')]
    ranks[rank] = np.arange(len(rank), dtype=np.float32) / len(rank)
    positive = kept[value[kept] > 0]
    order = positive[np.argsort(value[positive], kind='stable')]
    observed = np.zeros_like(ranks)
    observed[order] = (np.arange(len(order), dtype=np.float32) + 1) / len(order)
    score = 0.15 * ranks + 0.85 * observed
    return score

def flatten_planes(array):
    array = np.ascontiguousarray(array)
    return array.view(np.uint8).reshape(-1, array.dtype.itemsize).T.copy().tobytes()

def inflate_planes(payload, meta):
    dt = np.dtype(meta['dtype'])
    dimensions = tuple(meta['shape'])
    n = int(np.prod(dimensions))
    assert len(payload) == n * dt.itemsize
    return np.frombuffer(payload, dtype=np.uint8).reshape(dt.itemsize, n).T.copy().reshape(-1).view(dt).reshape(dimensions)
TENSORS = ('gauss_offset', 'fine_offset', 'coarse_feat', 'fine_spacing')

def native_weights(packet):
    with ZipFile(packet) as z:
        meta = json.loads(z.read('decoder.json'))
        assert meta['mode'] == 'group-fp16'
        rules = meta['tensors']
        ref = {}
        parent = inflate_planes(z.read('t/fine_parent'), rules['fine_parent']).astype(np.int64)
        order = np.argsort(parent, kind='stable')
        for name, p in rules.items():
            x = inflate_planes(z.read('t/' + name), p).astype(np.dtype(p['model_dtype']))
            if p['grouped_by_fine_parent']:
                y = np.empty_like(x)
                y[order] = x
                x = y
            ref[name] = x
    return (meta, ref)

def byte_value(z, key, a):
    a = np.ascontiguousarray(a)
    z.writestr(key, flatten_planes(a))
    return {'dtype': a.dtype.str, 'shape': list(a.shape)}

def bytes_read(z, key, shape):
    return inflate_planes(z.read(key), shape)

def scalar_pack(array, bits, block, z, key, signed, escapes):
    shape = array.shape
    a = array.reshape(-1, shape[-1]).astype(np.float32, copy=False)
    m, c = a.shape
    groups = np.arange(m) // block
    pad = -m % block
    ghost = np.pad(a, ((0, pad), (0, 0)), mode='edge').reshape(-1, block, c)
    if signed:
        limits = np.partition(np.abs(ghost), block - 2, axis=1)[:, block - 2, :] if escapes else np.abs(ghost).max(1)
        lo = np.zeros_like(limits)
    else:
        lo = ghost.min(1)
        limits = ghost.max(1) - lo
    bit = np.array(bits if isinstance(bits, (list, tuple)) else [bits] * c)
    codes = np.where(signed, (1 << bit - 1) - 1, (1 << bit) - 1)
    step = np.maximum(limits / codes, 1e-07).astype('<f2')
    offset = lo.astype('<f2')
    val = np.rint((a - offset[groups].astype(np.float32)) / step[groups].astype(np.float32))
    lower = np.where(signed, -codes, 0)
    bad = (val > codes) | (val < lower)
    q = np.minimum(np.maximum(val, lower), codes).astype(np.int16)
    s = np.where(q >= 0, q * 2, -q * 2 - 1).astype(np.uint16) if signed else q.astype(np.uint16)
    payload = bytearray()
    for j, n in enumerate(bit):
        for k in range(int(n)):
            payload.extend(np.packbits(s[:, j] >> k & 1, bitorder='little').tobytes())
    z.writestr(key + '/symbols', bytes(payload))
    meta = {'shape': shape, 'bits': bit.tolist(), 'block': block, 'signed': signed, 'step': byte_value(z, key + '/step', step)}
    if not signed:
        meta['offset'] = byte_value(z, key + '/offset', offset)
    if escapes:
        ids = np.flatnonzero(bad.ravel()).astype('<u4')
        vals = a.ravel()[ids].astype('<f2')
        meta['escape_ids'] = byte_value(z, key + '/escape_ids', ids)
        meta['escape_vals'] = byte_value(z, key + '/escape_vals', vals)
    return meta

def scalar_restore(z, key, meta):
    shape = tuple(meta['shape'])
    c = shape[-1]
    m = int(np.prod(shape)) // c
    bit = meta['bits']
    data = np.frombuffer(z.read(key + '/symbols'), dtype=np.uint8)
    width = (m + 7) // 8
    start = 0
    s = np.zeros((m, c), dtype=np.int16)
    for j, n in enumerate(bit):
        for k in range(n):
            s[:, j] |= np.unpackbits(data[start:start + width], bitorder='little')[:m].astype(np.int16) << k
            start += width
    assert start == len(data)
    if meta['signed']:
        q = np.where(s & 1, -((s + 1) // 2), s // 2)
    else:
        q = s
    ids = np.arange(m) // meta['block']
    out = q.astype(np.float32) * bytes_read(z, key + '/step', meta['step'])[ids].astype(np.float32)
    if 'offset' in meta:
        out += bytes_read(z, key + '/offset', meta['offset'])[ids].astype(np.float32)
    if 'escape_ids' in meta:
        out.ravel()[bytes_read(z, key + '/escape_ids', meta['escape_ids'])] = bytes_read(z, key + '/escape_vals', meta['escape_vals'])
    return out.reshape(shape)

def choices(upper, score, mode):
    keep = upper >= 0.0037
    index = np.flatnonzero(keep)
    rank = index[np.argsort(score[index], kind='stable')]
    tier = np.zeros(len(score), dtype=np.uint8)
    a, b = (int(0.36 * len(rank)), int(0.66 * len(rank)))
    tier[rank[:a]] = 1
    tier[rank[a:b]] = 2
    tier[rank[b:]] = 3
    return tier

def adaptive_pack(z, key, data, mode, profile, order):
    rates = {'T55': ((8, 8, 8, 9), (9, 9, 9, 10), (10, 10, 10, 11))}
    array = data.reshape(-1, 4)
    tier = choices(*profile, mode).reshape(data.shape[:2])[order].ravel()
    paths = {}
    for j, bits in enumerate(rates[mode], 1):
        x = array[tier == j]
        if not len(x):
            continue
        paths[str(j)] = scalar_pack(x, bits, 128, z, key + '/tier' + str(j), True, True)
    planes = np.stack([np.packbits(tier >> b & 1, bitorder='little') for b in range(2)])
    return {'kind': 'adaptive', 'tiers': paths, 'grouped': True, 'shape': data.shape, 'mask': byte_value(z, key + '/tier-mask', planes), 'counts': np.bincount(tier, minlength=4).tolist()}

def decode_adaptive(z, key, meta):
    blocks = bytes_read(z, key + '/tier-mask', meta['mask'])
    shape = tuple(meta['shape'])
    n = int(np.prod(shape[:-1]))
    tier = np.unpackbits(blocks[0], bitorder='little')[:n] + 2 * np.unpackbits(blocks[1], bitorder='little')[:n]
    g = np.zeros((n, 4), np.float32)
    for j, q in meta['tiers'].items():
        g[tier == int(j)] = scalar_restore(z, key + '/tier' + j, q)
    return (g.reshape(shape), (tier > 0).reshape(shape[:-1]))

def pack(scene, parent_path, upper, score, dest):
    mode = 'T55'
    meta, weights = native_weights(parent_path)
    order = np.argsort(weights['fine_parent'], kind='stable')
    params = ((9, 9, 9, 10), 12, 9, 10)
    profile = (np.ravel(upper), np.ravel(score))
    if any((a.size != weights['gauss_offset'].size // 4 or not np.isfinite(a).all() for a in profile)):
        raise ValueError('Expected one finite upper bound and score per Gaussian slot')
    src = {'sha256': digest(parent_path)}
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    coded = {}
    with ZipFile(dest, 'x', ZIP_LZMA) as z:
        for name, w in weights.items():
            key = 'a/' + name
            if name == 'gauss_offset':
                data = adaptive_pack(z, key, w[order], mode, profile, order)
            elif name in TENSORS:
                index = TENSORS.index(name)
                a = w[order] if index in (0, 1, 3) else w
                log_space = index == 3
                if log_space:
                    assert (a > 0).all()
                    a = np.log2(a)
                data = scalar_pack(a, params[index], (128, 64, 64, 128)[index], z, key, index != 3, index in (0, 1))
                data['kind'] = 'scalar'
                data['grouped'] = index in (0, 1, 3)
                if log_space:
                    data['transform'] = 'log2'
            else:
                a = w.astype('<u4') if name == 'fine_parent' else w
                rule = meta['tensors'][name]
                if rule['dtype'] == '<f2':
                    a = w.astype('<f2')
                data = byte_value(z, key, a)
                data['kind'] = 'exact'
                data['original_dtype'] = w.dtype.str
            coded[name] = data
        z.writestr('rd.json', json.dumps({'scene': scene, 'mode': mode, 'base_sha256': src['sha256'], 'cfg': meta['cfg'], 'scale': meta['scale'], 'version': 1, 'tensors': coded}, sort_keys=True))
    return dict(scene=scene, mode=mode, path=str(dest), sha256=digest(dest), actual_bytes=dest.stat().st_size, parent_sha256=src['sha256'])

def unpack(packet):
    with ZipFile(packet) as z:
        meta = json.loads(z.read('rd.json'))
        assert meta['version'] == 1
        info = meta['tensors']
        parents = bytes_read(z, 'a/fine_parent', info['fine_parent']).astype(np.int64)
        order = np.argsort(parents, kind='stable')
        w = {}
        mask = None
        for name, r in info.items():
            key = 'a/' + name
            methods = {'adaptive': decode_adaptive}
            if r['kind'] in methods:
                packed, retained = methods[r['kind']](z, key, r)
                a = np.empty_like(packed)
                a[order] = packed
                mask = np.empty_like(retained)
                mask[order] = retained
            elif r['kind'] == 'scalar':
                a = scalar_restore(z, key, r)
                if r.get('transform') == 'log2':
                    a = np.exp2(a)
                if r['grouped']:
                    b = np.empty_like(a)
                    b[order] = a
                    a = b
                if 'target_shape' in r:
                    a = a.reshape(r['target_shape'])
            else:
                a = bytes_read(z, key, r).astype(np.dtype(r['original_dtype']))
            w[name] = a.copy()
    return (meta, w, mask)
if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest='action', required=True)
    enc = sub.add_parser('encode')
    for key in ('scene', 'parent', 'profile', 'output'):
        enc.add_argument(key)
    dec = sub.add_parser('decode')
    dec.add_argument('packet')
    dec.add_argument('output')
    args = cli.parse_args()
    if args.action == 'encode':
        with np.load(args.profile, allow_pickle=False) as f:
            if str(f['parent_sha256'].item()) != digest(args.parent):
                raise ValueError('Profile belongs to another parent')
            print(pack(args.scene, args.parent, f['upper'], f['score'], args.output))
    else:
        meta, weights, mask = unpack(args.packet)
        with open(args.output, 'xb') as out:
            np.savez(out, **weights, retained=mask, metadata=json.dumps(meta))
