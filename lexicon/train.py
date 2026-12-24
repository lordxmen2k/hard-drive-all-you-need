"""Train the Lexicon: stream a corpus once and write the model file.

    python -m lexicon.train --corpus data/x.txt --out data/x.lex --mode sentence --vocab 50000 --orders 1,2,3 --cap 64
"""
import argparse
from .model import build


def main(argv=None):
    p = argparse.ArgumentParser(prog="lexicon.train")
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab", type=int, default=20000)
    p.add_argument("--mode", choices=["stream", "sentence"], default="stream")
    p.add_argument("--orders", default="1,2,3,4,5")
    p.add_argument("--cap", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--no-bonds", action="store_true")
    p.add_argument("--no-sentences", action="store_true")
    p.add_argument("--no-postings", action="store_true")
    p.add_argument("--dev-frac", type=float, default=0.0,
                   help="hold out this fraction of the corpus and fit the mixing weights on it")
    p.add_argument("--loss-iters", type=int, default=60, help="projected gradient steps of the fit")
    a = p.parse_args(argv)
    orders = tuple(int(x) for x in a.orders.split(",") if x.strip())
    h = build(a.corpus, a.out, vocab=a.vocab, mode=a.mode, orders=orders, cap=a.cap, seed=a.seed,
              bonds=not a.no_bonds, sentences=not a.no_sentences, postings=not a.no_postings,
              dev_frac=a.dev_frac, loss_iters=a.loss_iters)
    print("model:", a.out, "keys", h.get("K"), "sentences", h["n_sents"], "tokens", h["n_tokens"],
          "loss", h.get("loss"))


if __name__ == "__main__":
    main()
