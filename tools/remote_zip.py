#!/usr/bin/env python3
"""List or extract members of a zip file on a web server that answers HTTP Range
requests, without downloading the whole archive (ZIP64 aware, standard library only).

  remote_zip.py list URL
  remote_zip.py get URL MEMBER OUT_PATH     # stored or deflated members only

get writes OUT_PATH.part and renames it to OUT_PATH once the CRC matches the archive's; on a
mismatch the .part file is kept and the script stops.
"""
import struct, sys, urllib.request, zlib, os

def rng(url, a, b):
    req = urllib.request.Request(url, headers={'Range': 'bytes=%d-%d' % (a, b), 'User-Agent': 'remote_zip.py (Python urllib)'})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206:
            raise SystemExit('server ignored the Range header (status %d)' % r.status)
        cr = r.headers.get('Content-Range')
        if not cr or '/' not in cr:
            raise SystemExit('the server sent no Content-Range header')
        total = int(cr.split('/')[-1])
        data = r.read(b - a + 1)
    if not data:
        raise SystemExit('the server sent an empty range (bytes %d-%d)' % (a, b))
    return data, total

def central_directory(url):
    _, total = rng(url, 0, 0)
    tail, _ = rng(url, max(0, total - 65557), total - 1)
    i = tail.rfind(b'PK\x05\x06')
    if i < 0:
        raise SystemExit('no end-of-central-directory record')
    n, cd_size, cd_off = struct.unpack('<HII', tail[i + 10:i + 20])
    j = tail.rfind(b'PK\x06\x07', 0, i)            # ZIP64 locator
    if j >= 0:
        z64_off = struct.unpack('<Q', tail[j + 8:j + 16])[0]
        rec, _ = rng(url, z64_off, z64_off + 55)
        n, cd_size, cd_off = struct.unpack('<QQQ', rec[32:56])
    if cd_size > 256 << 20:
        raise SystemExit('central directory of %d bytes: too large' % cd_size)
    cd, _ = rng(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    for _ in range(n):
        (sig, _vm, _vn, _fl, meth, _t, _d, crc, csz, usz, fnl, exl, cml, _dn, _ia, _ea, loff) = \
            struct.unpack('<IHHHHHHIIIHHHHHII', cd[p:p + 46])
        name = cd[p + 46:p + 46 + fnl].decode('utf-8', 'replace')
        extra = cd[p + 46 + fnl:p + 46 + fnl + exl]
        q = 0
        while q + 4 <= len(extra):                 # ZIP64 extended information
            hid, hsz = struct.unpack('<HH', extra[q:q + 4])
            if hid == 1:
                vals = extra[q + 4:q + 4 + hsz]; k = 0
                if usz == 0xFFFFFFFF: usz = struct.unpack('<Q', vals[k:k + 8])[0]; k += 8
                if csz == 0xFFFFFFFF: csz = struct.unpack('<Q', vals[k:k + 8])[0]; k += 8
                if loff == 0xFFFFFFFF: loff = struct.unpack('<Q', vals[k:k + 8])[0]; k += 8
            q += 4 + hsz
        out.append(dict(name=name, method=meth, crc=crc, csize=csz, usize=usz, offset=loff))
        p += 46 + fnl + exl + cml
    return out, total

def get(url, member, out_path):
    entries, _ = central_directory(url)
    e = next((x for x in entries if x['name'] == member), None)
    if e is None:
        raise SystemExit('no member named %r' % member)
    hdr, _ = rng(url, e['offset'], e['offset'] + 29)
    fnl, exl = struct.unpack('<HH', hdr[26:30])
    start = e['offset'] + 30 + fnl + exl
    dec = zlib.decompressobj(-15) if e['method'] == 8 else None
    if e['method'] not in (0, 8):
        raise SystemExit('compression method %d not handled' % e['method'])
    crc, pos, end, chunk, written = 0, start, start + e['csize'], 32 << 20, 0
    tmp = out_path + '.part'
    with open(tmp, 'wb') as f:
        while pos < end:
            data, _ = rng(url, pos, min(pos + chunk, end) - 1)
            pos += len(data)
            while data:
                out = dec.decompress(data, e['usize'] - written + 1) if dec else data
                data = dec.unconsumed_tail if dec else b''
                crc = zlib.crc32(out, crc); f.write(out); written += len(out)
                if written > e['usize']:
                    raise SystemExit('member is larger than the archive says (%d bytes): stopped, file kept as %s' % (e['usize'], tmp))
                if dec and not out: break
        if dec:
            out = dec.flush(); crc = zlib.crc32(out, crc); f.write(out); written += len(out)
            if written > e['usize']:
                raise SystemExit('member is larger than the archive says (%d bytes): stopped, file kept as %s' % (e['usize'], tmp))
    if crc & 0xFFFFFFFF != e['crc']:
        raise SystemExit('CRC mismatch: %08x vs %08x (file kept as %s)' % (crc, e['crc'], tmp))
    os.replace(tmp, out_path)
    print('wrote %s, %d bytes, CRC %08x matches the archive' % (out_path, os.path.getsize(out_path), e['crc']))

if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('list', 'get') or (sys.argv[1] == 'get' and len(sys.argv) != 5):
        raise SystemExit(__doc__)
    if sys.argv[1] == 'list':
        entries, total = central_directory(sys.argv[2])
        print('archive %d bytes, %d members' % (total, len(entries)))
        for e in entries:
            print('%14d %14d m%d %s' % (e['usize'], e['csize'], e['method'], e['name']))
    elif sys.argv[1] == 'get':
        get(sys.argv[2], sys.argv[3], sys.argv[4])
