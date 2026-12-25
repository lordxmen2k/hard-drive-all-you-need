"""The decoder's own memory: a causal count of what it has just read, stacked on the ladder.

The file says p_file(w | context).  The decoder also keeps, in RAM, the k-words
contexts it has seen *in the stream it is reading* and their next words, and mixes:

    p_stream(w) = A + G * p_file(w)          (the stream's own rungs, backing off to the file)
    p            = (1 - lam) * p_file(w) + lam * p_stream(w)
    p            = (1 - mu)  * p + mu * count_in_last_L / L

so the memory of the stream is a second ladder whose bottom rung is the file.  It is
causal: the counts at a token are those of the tokens before it.  Nothing is written to
the file; the cost is the table in RAM and the words read.

The four settings are: the longest context kept (orders), the absolute discount of the
stream's counts, the weight of the stream ladder (lam), the window of recent words (L)
and its weight (mu).
"""
from collections import deque


class Reader:
    def __init__(self, orders=8, discount=0.75, lam=0.30, window=250, mu=0.10):
        self.orders = int(orders)
        self.discount = float(discount)
        self.lam = float(lam)
        self.window = int(window)
        self.mu = float(mu)
        self._cnt = [None] + [{} for _ in range(self.orders)]
        self._tot = [None] + [{} for _ in range(self.orders)]
        self._nd = [None] + [{} for _ in range(self.orders)]
        self._hist = deque(maxlen=max(self.orders, 1))
        self._seen = 0
        self._win = deque()
        self._wincnt = {}
        self.words_read = 0

    # ---- the stream's own rungs ---------------------------------------------------
    def stack(self, w):
        """(A, G) so that the stream ladder predicts p_stream(w) = A + G * p_file(w)."""
        A, G = 0.0, 1.0
        hist = list(self._hist)
        for k in range(1, min(self.orders, len(hist)) + 1):
            key = tuple(hist[-k:])
            d = self._cnt[k].get(key)
            if not d:
                continue
            tot = self._tot[k][key]
            if not tot:
                continue
            c = d.get(w, 0)
            f = self.discount * self._nd[k][key] / tot
            A = max(c - self.discount, 0.0) / tot + f * A
            G = f * G
        return A, G

    def mixture(self, w, p_file):
        """The probability the decoder gives word w when the file gives it p_file."""
        A, G = self.stack(w)
        p = (1.0 - self.lam) * p_file + self.lam * (A + G * p_file)
        if self.mu > 0.0 and self.window > 0:
            n = len(self._win)
            if n:
                p = (1.0 - self.mu) * p + self.mu * (self._wincnt.get(w, 0) / n)
        return p

    # ---- reading on ---------------------------------------------------------------
    def update(self, w):
        """Add the word just read to the memory."""
        hist = list(self._hist)
        for k in range(1, min(self.orders, len(hist)) + 1):
            key = tuple(hist[-k:])
            d = self._cnt[k].get(key)
            if d is None:
                self._cnt[k][key] = {w: 1}
                self._tot[k][key] = 1
                self._nd[k][key] = 1
            else:
                if w in d:
                    d[w] += 1
                else:
                    d[w] = 1
                    self._nd[k][key] += 1
                self._tot[k][key] += 1
        self._hist.append(w)
        self._seen += 1
        self.words_read += 1
        if self.mu > 0.0 and self.window > 0:
            self._win.append(w)
            self._wincnt[w] = self._wincnt.get(w, 0) + 1
            if len(self._win) > self.window:
                old = self._win.popleft()
                c = self._wincnt[old] - 1
                if c:
                    self._wincnt[old] = c
                else:
                    del self._wincnt[old]
