import argparse


parser = argparse.ArgumentParser(
    description="Train or evaluate RIVEL on cached OV-AVEBench features."
)

parser.add_argument("--n_epoch", type=int, default=10)
parser.add_argument("--train_batch_size", type=int, default=32)
parser.add_argument("--val_batch_size", type=int, default=32)
parser.add_argument("--test_batch_size", type=int, default=32)
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--snapshot_pref", type=str, default="./ExpResults/seed123")
parser.add_argument("--resume", type=str, default="")
parser.add_argument("--evaluate", action="store_true")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--clip_gradient", type=float, default=0.8)

parser.add_argument(
    "--val_data_type",
    choices=("total", "close", "open", "seen", "unseen"),
    default="total",
)
parser.add_argument(
    "--test_data_type",
    choices=("total", "close", "open", "seen", "unseen"),
    default="total",
)
parser.add_argument("--print_iter_freq", type=int, default=100)
parser.add_argument("--eval_freq", type=int, default=1)
