"""The Lexicon: a word-level language model that is a file.

dictionary (trie) + associations (bond quorums, sentence table, posting table) + one B-tree.
"""
__version__ = "0.2.0"
from .model import Lexicon, build, bond_of
from .reader import Reader
