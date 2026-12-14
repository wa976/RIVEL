import logging
from pathlib import Path
import time


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, value, n=1):
        self.val = value
        self.sum += value * n
        self.count += n
        self.avg = self.sum / self.count


def prepare_logger(args):
    logger = logging.getLogger("rivel")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    output_dir = Path(args.snapshot_pref)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
    suffix = "-Eval" if args.evaluate else "-Train"
    file_handler = logging.FileHandler(
        output_dir / f"{timestamp}{suffix}.log",
        mode="w",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
