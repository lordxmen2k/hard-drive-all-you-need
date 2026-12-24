"""The mark and the bond: the encoding of the Lexicon.

A word's mark is a 64-bit word.  A context of k words is encoded as a bond:
the marks of its words, each rotated left by its position and XORed, with an
order salt so that bonds of different lengths are disjoint.  Two properties:

  rolling   b <- rotl(b,1) XOR mark(new) XOR ...   (three bit operations)
  nested    every shorter context is the same bond with one term XORed out

so the backoff ladder is derived from the longest bond, not looked up.
"""
import numpy as np

M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_SALT_BASE = np.uint64(0x9E3779B97F4A7C15)


def rotl(x, i):
    i = int(i) & 63
    if i == 0:
        return x
    return (x << np.uint64(i)) | (x >> np.uint64(64 - i))


def salt(k):
    return np.uint64(int(_SALT_BASE) * (k + 1) & 0xFFFFFFFFFFFFFFFF)


def keys_for(seq, k, marks):
    """Bond of every position's last k words.  Returns (keys, next_word)."""
    n = len(seq) - k
    ks = np.full(n, salt(k), dtype=np.uint64)
    for i in range(k):
        ks ^= rotl(marks[seq[k - 1 - i: len(seq) - 1 - i]], i)
    return ks, seq[k:len(seq)]


def suffix_bond(bond_k, mark_dropped, i_k, k):
    """bond of the last k-1 words derived from the bond of the last k words.

    bond_k holds rotl(m, j) for j = 0..k-1 of words t, t-1, ... t-k+1.
    Dropping the oldest term (position k-1) and re-salting gives the k-1 bond.
    """
    return bond_k ^ rotl(mark_dropped, k - 1) ^ salt(k) ^ salt(k - 1)
