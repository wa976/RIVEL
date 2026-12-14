"""Random seen/unseen class splits for UnAV-100.

Training uses the seen classes only, evaluation uses all 100 classes.
"""
import random as _random
from config_unav import cfg

NUM_CLASSES = cfg.NUM_CLASSES
BG_FULL = cfg.BG_CLASS_ID


class OVSplit:
    def __init__(self, seen, name="ov"):
        self.name = name
        self.seen = sorted(seen)
        self.seen_set = set(self.seen)
        self.unseen = [c for c in range(NUM_CLASSES) if c not in self.seen_set]
        self.unseen_set = set(self.unseen)
        # seen classes are renumbered 0..num_seen-1, background is num_seen
        self.old2new = {c: i for i, c in enumerate(self.seen)}
        self.new2old = {i: c for c, i in self.old2new.items()}
        self.seen_bg = len(self.seen)
        self.seen_rows = self.seen + [BG_FULL]  # rows of the text features
        self.num_seen = len(self.seen)

    def is_unseen(self, c):
        return c in self.unseen_set

    @classmethod
    def random(cls, seed, n_unseen, name=None):
        rng = _random.Random(seed)
        unseen = set(rng.sample(range(NUM_CLASSES), n_unseen))
        seen = [c for c in range(NUM_CLASSES) if c not in unseen]
        return cls(seen, name=name or f"seed{seed}_{NUM_CLASSES - n_unseen}-{n_unseen}")
