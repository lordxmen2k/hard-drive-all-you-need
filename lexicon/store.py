"""The paged store: fixed 4 KiB pages, a page cache that counts reads, the B-tree, and the cell regions.

Everything the model keeps is on pages.  A lookup is a descent of the B-tree
(one page read per level) followed by a read of the key's cell chain.  The
Pager counts every page it fetches, so the cost of a decode is a measured
number, not an estimate.
"""
import struct
from collections import OrderedDict
import numpy as np

PAGE = 4096
FIELDS = 13                                  # a..m
ENTRY = 8 + 4 * FIELDS                       # 60 bytes
LEAF_CAP = PAGE // ENTRY                     # 68 entries per leaf page
NODE_CAP = (PAGE - 3) // 12                  # 341 children per internal page
ENTRY_FMT = "<Q" + "I" * FIELDS
ENTRY_FMT_LEAF = "<" + "I" * FIELDS
FIELD_NAMES = list("abcdefghijklm")
ENTRY_DTYPE = np.dtype([("key", "<u8")] + [(c, "<u4") for c in FIELD_NAMES])
# The narrow entry: a key with exactly one successor stores the successor inline
# (word id and count); its smoothing statistics are functions of that one count.
NARROW_U2 = np.dtype([("key", "<u8"), ("word", "<u2"), ("count", "<u2")])
NARROW_U4 = np.dtype([("key", "<u8"), ("word", "<u4"), ("count", "<u4")])
SINGLE = 0xFFFFFFFF             # the sentinel: the entry's successor is inline


class Pager:
    """A file of pages with a fixed-size cache and a count of every page read."""

    def __init__(self, path, mode="rb", cache=256):
        self.path = path
        self.f = open(path, mode)
        self.cap = cache
        self.cache = OrderedDict()
        self.reads = 0
        self.hits = 0
        if mode == "rb":
            self.f.seek(0, 2)
            self.n_pages = self.f.tell() // PAGE

    def reset_stats(self):
        self.reads = 0
        self.hits = 0

    def page(self, pno):
        b = self.cache.get(pno)
        if b is not None:
            self.hits += 1
            self.cache.move_to_end(pno)
            return b
        self.reads += 1
        self.f.seek(pno * PAGE)
        b = self.f.read(PAGE)
        if len(b) < PAGE:
            b = b + b"\0" * (PAGE - len(b))
        self.cache[pno] = b
        if len(self.cache) > self.cap:
            self.cache.popitem(last=False)
        return b

    def span(self, byte_off, nbytes):
        """Read nbytes starting at byte_off.  Counts one read per page touched."""
        out = bytearray()
        p = byte_off // PAGE
        end = byte_off + nbytes
        cur = byte_off
        while cur < end:
            pg = self.page(p)
            s = cur - p * PAGE
            e = min(PAGE, end - p * PAGE)
            out += pg[s:e]
            cur = p * PAGE + PAGE
            p += 1
        return bytes(out)

    def close(self):
        self.f.close()


class Writer:
    """Sequential page writer.  Region builders append pages and remember the first page."""

    def __init__(self, path):
        self.f = open(path, "wb")
        self.n_pages = 0

    def region(self, blob):
        """Append a byte blob, zero-padded to whole pages.  Returns its first page."""
        p0 = self.n_pages
        pad = (-len(blob)) % PAGE
        self.f.write(blob)
        if pad:
            self.f.write(b"\0" * pad)
        self.n_pages += (len(blob) + pad) // PAGE
        return p0

    def pages(self, pages):
        p0 = self.n_pages
        for pg in pages:
            assert len(pg) == PAGE
            self.f.write(pg)
        self.n_pages += len(pages)
        return p0

    def close(self):
        self.f.close()


def make_entries(cols):
    """cols: dict with numpy arrays key, a..m (same length, sorted by key)."""
    n = len(cols["key"])
    e = np.zeros(n, dtype=ENTRY_DTYPE)
    e["key"] = cols["key"]
    for c in FIELD_NAMES:
        e[c] = cols.get(c, np.zeros(n, dtype=np.uint32))
    return e


def pack_leaf(chunk, dtype=ENTRY_DTYPE):
    b = bytearray(PAGE)
    b[0] = 0
    n = len(chunk)
    struct.pack_into("<H", b, 1, n)
    b[3:3 + n * dtype.itemsize] = chunk.tobytes()
    return bytes(b)


def pack_node(children):
    b = bytearray(PAGE)
    b[0] = 1
    struct.pack_into("<H", b, 1, len(children))
    off = 3
    for k, p in children:
        struct.pack_into("<QI", b, off, int(k), int(p))
        off += 12
    return bytes(b)


def build_btree(writer, entries, dtype=ENTRY_DTYPE):
    """entries: numpy structured array (dtype), sorted by key.  Returns the root page."""
    n = len(entries)
    if n == 0:
        raise ValueError("empty tree")
    cap = (PAGE - 3) // dtype.itemsize
    pages = []
    base = writer.n_pages
    level = []
    for i in range(0, n, cap):
        chunk = entries[i:i + cap]
        pages.append(pack_leaf(chunk, dtype))
        level.append((int(chunk["key"][0]), base + len(pages) - 1))
    while len(level) > 1:
        new = []
        for i in range(0, len(level), NODE_CAP):
            chunk = level[i:i + NODE_CAP]
            pages.append(pack_node(chunk))
            new.append((chunk[0][0], base + len(pages) - 1))
        level = new
    writer.pages(pages)
    return level[0][1]


def _leaf_fmt(dtype):
    if dtype is ENTRY_DTYPE or dtype == ENTRY_DTYPE:
        return ENTRY_FMT_LEAF
    rest = [f[1] for f in dtype.descr[1:]]
    return "<" + "".join({"<u2": "H", "<u4": "I"}[r] for r in rest)


def btree_get(pager, root, key, dtype=ENTRY_DTYPE):
    """Return the fields of key as a tuple, or None."""
    esz = dtype.itemsize
    fmt = _leaf_fmt(dtype)
    p = root
    while True:
        b = pager.page(p)
        typ = b[0]
        n = struct.unpack_from("<H", b, 1)[0]
        if typ == 0:
            lo, hi = 0, n - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                k = struct.unpack_from("<Q", b, 3 + mid * esz)[0]
                if k == key:
                    return struct.unpack_from(fmt, b, 3 + mid * esz + 8)
                if k < key:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return None
        first = struct.unpack_from("<Q", b, 3)[0]
        if key < first:
            return None
        lo, hi, best = 0, n - 1, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            k = struct.unpack_from("<Q", b, 3 + mid * 12)[0]
            if k <= key:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        p = struct.unpack_from("<I", b, 3 + best * 12 + 8)[0]


def walk_leaves(pager, root):
    """Every leaf page's raw bytes in key order."""
    stack = [root]
    out = []
    while stack:
        p = stack.pop()
        b = pager.page(p)
        if b[0] == 0:
            out.append((p, b))
        else:
            n = struct.unpack_from("<H", b, 1)[0]
            for i in range(n - 1, -1, -1):
                stack.append(struct.unpack_from("<I", b, 3 + i * 12 + 8)[0])
    return out


def read_entries(pager, root, dtype=ENTRY_DTYPE):
    """All leaf entries of a B-tree, in key order (the bulk-load path)."""
    leaves = walk_leaves(pager, root)
    parts = []
    for pno, b in leaves:
        n = struct.unpack_from("<H", b, 1)[0]
        parts.append(np.frombuffer(b, dtype=dtype, count=n, offset=3))
    if not parts:
        return np.zeros(0, dtype=dtype)
    return np.concatenate(parts)


def tree_depth(pager, root):
    p = root
    d = 1
    while True:
        b = pager.page(p)
        if b[0] == 0:
            return d
        d += 1
        p = struct.unpack_from("<I", b, 3 + 8)[0]
