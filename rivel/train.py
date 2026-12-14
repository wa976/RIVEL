import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from config import cfg
from configs.opts import parser
from dataset import OVAVEDataset
from utils import AverageMeter, prepare_logger
from utils.eval_metrics import event_level, segment_level
from localizer import RIVEL


parser.add_argument("--lambda_pv", type=float, default=0.5)
parser.add_argument("--lambda_state", type=float, default=0.5)
parser.add_argument("--lambda_retrieval", type=float, default=1.0)
parser.add_argument(
    "--lambda_contrast",
    type=float,
    default=0.5,
    help="weight of the BCE loss on tau",
)
parser.add_argument("--hardneg_topk", type=int, default=2)
args = parser.parse_args()

SEED = args.seed
random.seed(SEED)
np.random.seed(seed=SEED)
torch.manual_seed(seed=SEED)
torch.cuda.manual_seed_all(seed=SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if not os.path.exists(args.snapshot_pref):
    os.makedirs(args.snapshot_pref, exist_ok=True)

logger = prepare_logger(args)
logger.info("\nRuntime args\n\n{}\n".format(json.dumps(vars(args), indent=4)))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Stage 4 target during training (Supp. Table 16)
#   oracle      ground-truth class (default)
#   retrieved   retrieved class
#   mixed:p     retrieved class with probability p
#   sched:p     same, p increases linearly from 0
#   perturb:q   random wrong class with probability q
TARGET_MODE = os.environ.get("RIVEL_TARGET_MODE", "oracle")
SKIP_NONFINITE = os.environ.get("RIVEL_SKIP_NONFINITE", "0") == "1"
RIVEL_OPTIONS = {
    k: v for k, v in os.environ.items()
    if k.startswith("RIVEL_") and k not in ("RIVEL_CKPT_ROOT", "RIVEL_OUTPUT_DIR")
}
logger.info("RIVEL options: " + json.dumps(RIVEL_OPTIONS, sort_keys=True))
# read back by evaluate.py
with open(os.path.join(args.snapshot_pref, "options.json"), "w") as f:
    json.dump(RIVEL_OPTIONS, f, indent=2, sort_keys=True)


def training_target_ids(category_labels, epoch, bg_flag):
    # -1 means "use the retrieved class"
    if TARGET_MODE == "oracle":
        return category_labels
    kind, _, value = TARGET_MODE.partition(":")
    rate = float(value) if value else 1.0
    if kind == "sched":
        rate = rate * min(1.0, epoch / max(1, args.n_epoch - 1))
    pick = torch.rand(category_labels.shape, device=category_labels.device) < rate
    if kind in ("retrieved", "mixed", "sched"):
        return torch.where(pick, torch.full_like(category_labels, -1), category_labels)
    if kind == "perturb":
        shift = torch.randint(1, bg_flag + 1, category_labels.shape, device=category_labels.device)
        wrong = (category_labels + shift) % (bg_flag + 1)
        return torch.where(pick, wrong, category_labels)
    raise ValueError(f"Unknown RIVEL_TARGET_MODE: {TARGET_MODE}")


def build_dataloader(split, batch_size, eval_data_type="total", debug=False, shuffle=False):
    dataset = OVAVEDataset(
        split=split,
        eval_data_type=eval_data_type,
        debug=debug,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True)


def compute_accuracy(pred_logits, full_labels):
    pred = pred_logits.max(dim=-1)[1]
    return pred.eq(full_labels).sum().double() / pred.numel()


def compute_seg_eve_scores(pred_logits, avc_labels, category_labels, bg_flag):
    def obtain_pred_mat(logits):
        pred_cls_ids = logits.max(dim=-1)[1]
        batch_size, time_steps = pred_cls_ids.shape
        pred_mat = torch.zeros(batch_size, bg_flag + 1, time_steps, device=logits.device)
        for i in range(batch_size):
            pred_mat[i].scatter_(0, pred_cls_ids[i].unsqueeze(0), 1.0)
        return np.asarray(pred_mat.detach().cpu().tolist())

    def obtain_gt_mat():
        batch_size, time_steps = avc_labels.shape
        gt_mat = torch.zeros(batch_size, bg_flag + 1, time_steps, device=avc_labels.device)
        for i in range(batch_size):
            class_id = category_labels[i].item()
            if class_id != bg_flag:
                gt_mat[i, class_id] = avc_labels[i]
                gt_mat[i, bg_flag] = 1 - avc_labels[i]
            else:
                gt_mat[i, bg_flag] = 1 - avc_labels[i]
        return np.asarray(gt_mat.detach().cpu().tolist())

    pred = obtain_pred_mat(pred_logits)
    targets = obtain_gt_mat()
    batch_size = avc_labels.shape[0]
    seg_fscore = np.zeros(batch_size)
    eve_fscore = np.zeros(batch_size)
    for i in range(batch_size):
        seg_fscore[i] = segment_level(pred[i], targets[i])
        eve_fscore[i] = event_level(pred[i], targets[i])
    return float(np.mean(seg_fscore)), float(np.mean(eve_fscore))


def compute_binary_stats(pred_mask, gt_mask):
    tp = (pred_mask & gt_mask).float().sum()
    fp = (pred_mask & (~gt_mask)).float().sum()
    fn = ((~pred_mask) & gt_mask).float().sum()
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-6)
    return precision, recall, f1


def masked_accuracy(pred_ids, gt_ids, mask):
    mask = mask.float()
    denom = mask.sum().clamp_min(1.0)
    return ((pred_ids == gt_ids).float() * mask).sum() / denom


def build_state_targets(outputs, avc_labels):
    target_state = avc_labels.float()
    counter_support = torch.sigmoid(2.0 * outputs["rival_minus_target"].detach()) * torch.sigmoid(2.0 * outputs["pv_rival_logit"].detach())
    rival_state = (1.0 - target_state) * counter_support
    background_state = (1.0 - target_state) * (1.0 - counter_support)
    state_targets = torch.stack(
        [target_state, rival_state, background_state],
        dim=-1,
    )
    state_targets = state_targets / state_targets.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return state_targets


def compute_state_acc(pred_ids, target_dist):
    target_ids = target_dist.argmax(dim=-1)
    return (pred_ids == target_ids).float().mean()


def build_hardneg_mask(outputs, bg_mask):
    score = (
        outputs["target_bg_margin"].detach()
        + 0.5 * outputs["target_state_prob"].detach()
    )
    score = score.masked_fill(~bg_mask, -1e9)
    topk = min(max(1, args.hardneg_topk), score.shape[1])
    topk_idx = score.topk(k=topk, dim=1).indices
    hardneg_mask = torch.zeros_like(bg_mask, dtype=torch.bool)
    hardneg_mask.scatter_(1, topk_idx, True)
    return hardneg_mask & bg_mask


def compute_diagnostics(outputs, full_labels, category_labels, bg_flag, state_targets):
    audio_ids = outputs["audio_top1_idx"]
    visual_ids = outputs["visual_top1_idx"]
    fused_ids = outputs["fused_top1_idx"]
    pv_ids = outputs["pv_top1_idx"]
    final_ids = outputs["final_top1_idx"]

    gt_fg = full_labels != bg_flag
    pred_fg = final_ids != bg_flag
    bg_mask = ~gt_fg
    hardneg_mask = build_hardneg_mask(outputs, bg_mask)
    gt_ids = category_labels.unsqueeze(1).expand_as(final_ids)
    fg_precision, fg_recall, fg_f1 = compute_binary_stats(pred_fg, gt_fg)

    retrieval_acc = (outputs["retrieval_ids"] == category_labels).float().mean()
    rival_hits_gt = (outputs["rival_ids"] == category_labels.unsqueeze(-1)).any(dim=-1).float().mean()
    state_pred = outputs["state_logits"].argmax(dim=-1)
    rank_gap = outputs["target_bg_margin"].new_tensor(0.0)
    valid_gap = 0
    for i in range(outputs["target_bg_margin"].shape[0]):
        pos_vals = outputs["target_bg_margin"][i][gt_fg[i]]
        neg_vals = outputs["target_bg_margin"][i][hardneg_mask[i]]
        if pos_vals.numel() == 0 or neg_vals.numel() == 0:
            continue
        rank_gap = rank_gap + (pos_vals.mean() - neg_vals.mean())
        valid_gap += 1
    if valid_gap > 0:
        rank_gap = rank_gap / valid_gap

    return {
        "same_top1": outputs["same_top1"].float().mean(),
        "audio_fg_cls_acc": masked_accuracy(audio_ids, gt_ids, gt_fg),
        "visual_fg_cls_acc": masked_accuracy(visual_ids, gt_ids, gt_fg),
        "fused_fg_cls_acc": masked_accuracy(fused_ids, gt_ids, gt_fg),
        "pv_fg_cls_acc": masked_accuracy(pv_ids, gt_ids, gt_fg),
        "final_fg_cls_acc": masked_accuracy(final_ids, gt_ids, gt_fg),
        "gt_fg_rate": gt_fg.float().mean(),
        "pred_fg_rate": pred_fg.float().mean(),
        "fg_precision": fg_precision,
        "fg_recall": fg_recall,
        "fg_f1": fg_f1,
        "false_reject_rate": (((~pred_fg) & gt_fg).float().sum() / gt_fg.float().sum().clamp_min(1.0)),
        "false_alarm_rate": ((pred_fg & bg_mask).float().sum() / bg_mask.float().sum().clamp_min(1.0)),
        "target_state_prob": outputs["target_state_prob"].mean(),
        "rival_state_prob": outputs["rival_state_prob"].mean(),
        "background_state_prob": outputs["background_state_prob"].mean(),
        "retrieval_acc": retrieval_acc,
        "retrieval_conf": outputs["retrieval_conf"].mean(),
        "rival_conf": outputs["rival_conf"].mean(),
        "retrieval_margin": outputs["retrieval_margin"].mean(),
        "rival_hits_gt": rival_hits_gt,
        "rival_attn_entropy": outputs["rival_attn_entropy"].mean(),
        "target_bg_margin": outputs["target_bg_margin"].mean(),
        "hardneg_rate": hardneg_mask.float().mean(),
        "rank_gap": rank_gap,
        "state_acc": compute_state_acc(state_pred, state_targets),
        "state_f_gt": state_targets[..., 0].mean(),
        "state_cf_gt": state_targets[..., 1].mean(),
        "state_n_gt": state_targets[..., 2].mean(),
        "contrast_score_fg": (outputs["contrast_score"] * gt_fg.float()).sum() / gt_fg.float().sum().clamp_min(1.0),
        "contrast_score_bg": (outputs["contrast_score"] * bg_mask.float()).sum() / bg_mask.float().sum().clamp_min(1.0),
    }


def compute_losses(outputs, full_labels, avc_labels, category_labels, state_targets):
    loss = F.cross_entropy(
        outputs["final_logits"].permute(0, 2, 1),
        full_labels,
    )
    if args.lambda_pv:
        loss = loss + args.lambda_pv * F.cross_entropy(
            outputs["pv_logits"].permute(0, 2, 1),
            full_labels,
        )
    if args.lambda_retrieval:
        loss = loss + args.lambda_retrieval * F.cross_entropy(
            outputs["retrieval_logits"],
            category_labels,
        )
    if args.lambda_state:
        loss = loss + args.lambda_state * F.kl_div(
            F.log_softmax(outputs["state_logits"], dim=-1),
            state_targets,
            reduction="batchmean",
        )
    if args.lambda_contrast:
        loss = loss + args.lambda_contrast * F.binary_cross_entropy_with_logits(
            outputs["contrast_score"],
            avc_labels.float(),
        )
    return loss


def log_progress(prefix, epoch, n_iter, total_iters, losses, accs, segs, eves, diag_meters):
    logger.info(
        f"{prefix} [{epoch}/{n_iter}/{total_iters}]\t"
        f"Loss {losses.val:.4f} ({losses.avg:.4f})\t"
        f"Acc {accs.val:.4f} ({accs.avg:.4f})\t"
        f"SegF1 {segs.val:.4f} ({segs.avg:.4f})\t"
        f"EveF1 {eves.val:.4f} ({eves.avg:.4f})"
    )
    logger.info(
        "Class acc\t"
        f"SameTop1 {diag_meters['same_top1'].val:.4f} ({diag_meters['same_top1'].avg:.4f})\t"
        f"AudFG {diag_meters['audio_fg_cls_acc'].val:.4f} ({diag_meters['audio_fg_cls_acc'].avg:.4f})\t"
        f"VisFG {diag_meters['visual_fg_cls_acc'].val:.4f} ({diag_meters['visual_fg_cls_acc'].avg:.4f})\t"
        f"FusFG {diag_meters['fused_fg_cls_acc'].val:.4f} ({diag_meters['fused_fg_cls_acc'].avg:.4f})\t"
        f"PVFG {diag_meters['pv_fg_cls_acc'].val:.4f} ({diag_meters['pv_fg_cls_acc'].avg:.4f})\t"
        f"FinalFG {diag_meters['final_fg_cls_acc'].val:.4f} ({diag_meters['final_fg_cls_acc'].avg:.4f})"
    )
    logger.info(
        "Foreground\t"
        f"FGP {diag_meters['fg_precision'].val:.4f} ({diag_meters['fg_precision'].avg:.4f})\t"
        f"FGR {diag_meters['fg_recall'].val:.4f} ({diag_meters['fg_recall'].avg:.4f})\t"
        f"FGF1 {diag_meters['fg_f1'].val:.4f} ({diag_meters['fg_f1'].avg:.4f})\t"
        f"GTFG {diag_meters['gt_fg_rate'].val:.4f} ({diag_meters['gt_fg_rate'].avg:.4f})\t"
        f"PredFG {diag_meters['pred_fg_rate'].val:.4f} ({diag_meters['pred_fg_rate'].avg:.4f})\t"
        f"FR {diag_meters['false_reject_rate'].val:.4f} ({diag_meters['false_reject_rate'].avg:.4f})\t"
        f"FA {diag_meters['false_alarm_rate'].val:.4f} ({diag_meters['false_alarm_rate'].avg:.4f})"
    )
    logger.info(
        "Retrieval\t"
        f"RetAcc {diag_meters['retrieval_acc'].val:.4f} ({diag_meters['retrieval_acc'].avg:.4f})\t"
        f"RetConf {diag_meters['retrieval_conf'].val:.4f} ({diag_meters['retrieval_conf'].avg:.4f})\t"
        f"RivConf {diag_meters['rival_conf'].val:.4f} ({diag_meters['rival_conf'].avg:.4f})\t"
        f"Margin {diag_meters['retrieval_margin'].val:.4f} ({diag_meters['retrieval_margin'].avg:.4f})\t"
        f"RivEnt {diag_meters['rival_attn_entropy'].val:.4f} ({diag_meters['rival_attn_entropy'].avg:.4f})\t"
        f"TBgMarg {diag_meters['target_bg_margin'].val:.4f} ({diag_meters['target_bg_margin'].avg:.4f})\t"
        f"HNeg {diag_meters['hardneg_rate'].val:.4f} ({diag_meters['hardneg_rate'].avg:.4f})\t"
        f"RankGap {diag_meters['rank_gap'].val:.4f} ({diag_meters['rank_gap'].avg:.4f})"
    )


def run_epoch(model, loader, optimizer, epoch, training, bg_flag):
    losses = AverageMeter()
    accuracy = AverageMeter()
    seg_fscore = AverageMeter()
    eve_fscore = AverageMeter()
    meter_names = [
        "same_top1", "audio_fg_cls_acc", "visual_fg_cls_acc", "fused_fg_cls_acc", "pv_fg_cls_acc", "final_fg_cls_acc",
        "gt_fg_rate", "pred_fg_rate", "fg_precision", "fg_recall", "fg_f1", "false_reject_rate", "false_alarm_rate",
        "target_state_prob", "rival_state_prob", "background_state_prob", "retrieval_acc", "retrieval_conf",
        "rival_conf", "retrieval_margin", "rival_hits_gt", "rival_attn_entropy",
        "target_bg_margin", "hardneg_rate", "rank_gap", "state_acc", "state_f_gt", "state_cf_gt", "state_n_gt",
        "contrast_score_fg", "contrast_score_bg",
    ]
    diag_meters = {name: AverageMeter() for name in meter_names}

    prefix = "Train" if training else "Eval"
    model.train() if training else model.eval()

    for n_iter, batch_data in enumerate(loader):
        audio_features, visual_features, text_features, full_labels, _, avc_labels, category_labels, _ = batch_data
        audio_features = audio_features.to(DEVICE)
        visual_features = visual_features.to(DEVICE)
        text_features = text_features[0].to(DEVICE)
        full_labels = full_labels.to(DEVICE)
        avc_labels = avc_labels.to(DEVICE)
        category_labels = category_labels.squeeze(1).to(DEVICE)

        with torch.set_grad_enabled(training):
            oracle_ids = training_target_ids(category_labels, epoch, bg_flag) if training else None
            outputs = model(audio_features, visual_features, text_features, bg_flag, oracle_ids=oracle_ids)
            supervised_avc = avc_labels
            if training and TARGET_MODE != "oracle":
                # a wrong target is background in every segment
                target_correct = (outputs["decode_ids"] == category_labels).float().unsqueeze(1)
                supervised_avc = avc_labels * target_correct
            state_targets = build_state_targets(outputs, supervised_avc)
            loss = compute_losses(outputs, full_labels, supervised_avc, category_labels, state_targets)
            if training and SKIP_NONFINITE and not torch.isfinite(loss):
                logger.warning(f"non-finite loss at epoch {epoch} iter {n_iter}; step skipped")
                optimizer.zero_grad()
                continue
            if training:
                optimizer.zero_grad()
                loss.backward()
                if args.clip_gradient is not None:
                    clip_grad_norm_(model.parameters(), args.clip_gradient)
                optimizer.step()

        batch_size = audio_features.size(0)
        acc = compute_accuracy(outputs["final_logits"], full_labels)
        seg_f, eve_f = compute_seg_eve_scores(outputs["final_logits"], avc_labels, category_labels, bg_flag)
        diag = compute_diagnostics(outputs, full_labels, category_labels, bg_flag, state_targets)

        losses.update(loss.item(), batch_size * full_labels.shape[1])
        accuracy.update(acc.item(), batch_size * full_labels.shape[1])
        seg_fscore.update(seg_f, 1)
        eve_fscore.update(eve_f, 1)
        for name, value in diag.items():
            diag_meters[name].update(float(value), 1)

        if n_iter % args.print_iter_freq == 0:
            log_progress(prefix, epoch, n_iter, len(loader), losses, accuracy, seg_fscore, eve_fscore, diag_meters)

    split_name = f"{loader.dataset.split}-{loader.dataset.eval_data_type}"
    logger.info(
        f"{split_name} results\tAcc: {accuracy.avg:.4f}\tSegF1: {seg_fscore.avg:.4f}\t"
        f"EveF1: {eve_fscore.avg:.4f}\tAvg: {(accuracy.avg + seg_fscore.avg + eve_fscore.avg) / 3:.4f}"
    )
    logger.info(
        f"{split_name} class acc\tSameTop1: {diag_meters['same_top1'].avg:.4f}\t"
        f"AudFG: {diag_meters['audio_fg_cls_acc'].avg:.4f}\t"
        f"VisFG: {diag_meters['visual_fg_cls_acc'].avg:.4f}\t"
        f"FusFG: {diag_meters['fused_fg_cls_acc'].avg:.4f}\t"
        f"PVFG: {diag_meters['pv_fg_cls_acc'].avg:.4f}\t"
        f"FinalFG: {diag_meters['final_fg_cls_acc'].avg:.4f}"
    )
    logger.info(
        f"{split_name} foreground\tFGP/R/F1: "
        f"{diag_meters['fg_precision'].avg:.4f}/{diag_meters['fg_recall'].avg:.4f}/{diag_meters['fg_f1'].avg:.4f}\t"
        f"GTFG: {diag_meters['gt_fg_rate'].avg:.4f}\tPredFG: {diag_meters['pred_fg_rate'].avg:.4f}\t"
        f"FR: {diag_meters['false_reject_rate'].avg:.4f}\tFA: {diag_meters['false_alarm_rate'].avg:.4f}"
    )
    logger.info(
        f"{split_name} retrieval\tRetAcc: {diag_meters['retrieval_acc'].avg:.4f}\t"
        f"RetConf: {diag_meters['retrieval_conf'].avg:.4f}\tRivConf: {diag_meters['rival_conf'].avg:.4f}\t"
        f"Margin: {diag_meters['retrieval_margin'].avg:.4f}\tRivalHitsGT: {diag_meters['rival_hits_gt'].avg:.4f}\t"
        f"TBgMarg: {diag_meters['target_bg_margin'].avg:.4f}\tHNeg: {diag_meters['hardneg_rate'].avg:.4f}\t"
        f"RankGap: {diag_meters['rank_gap'].avg:.4f}\t"
        f"State(T/R/B): {diag_meters['target_state_prob'].avg:.4f}/"
        f"{diag_meters['rival_state_prob'].avg:.4f}/"
        f"{diag_meters['background_state_prob'].avg:.4f}\t"
        f"StateAcc: {diag_meters['state_acc'].avg:.4f}\t"
        f"GT(T/R/B): {diag_meters['state_f_gt'].avg:.4f}/"
        f"{diag_meters['state_cf_gt'].avg:.4f}/"
        f"{diag_meters['state_n_gt'].avg:.4f}\t"
        f"TauFG: {diag_meters['contrast_score_fg'].avg:.4f}\t"
        f"TauBG: {diag_meters['contrast_score_bg'].avg:.4f}"
    )
    return (accuracy.avg + seg_fscore.avg + eve_fscore.avg) / 3


def save_checkpoint(model):
    checkpoint_path = f"{args.snapshot_pref}/task_RIVEL_best_model.pth.tar"
    torch.save(model.state_dict(), checkpoint_path)
    logger.info(f"best model is saved to {checkpoint_path}")


def main():
    train_loader = build_dataloader("train", args.train_batch_size, debug=args.debug, shuffle=True)
    val_loader = build_dataloader("val", args.val_batch_size, args.val_data_type, args.debug, False)
    test_loader = build_dataloader("test", args.test_batch_size, args.test_data_type, args.debug, False)

    model = RIVEL(cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if os.path.isfile(args.resume):
        logger.info(f"Loading checkpoint: {args.resume}")
        model.load_state_dict(torch.load(args.resume, map_location=DEVICE))
    elif args.resume:
        raise FileNotFoundError(args.resume)

    selection_loader = val_loader
    bg_flag = selection_loader.dataset.bg_flag

    if args.evaluate:
        logger.info("evaluating on the test split")
        run_epoch(model, test_loader, None, epoch=0, training=False, bg_flag=test_loader.dataset.bg_flag)
        return

    best_score = -1.0
    best_epoch = -1
    for epoch in range(args.n_epoch):
        run_epoch(model, train_loader, optimizer, epoch=epoch, training=True, bg_flag=train_loader.dataset.bg_flag)
        if (epoch % args.eval_freq == 0) or (epoch == args.n_epoch - 1):
            score = run_epoch(model, selection_loader, None, epoch=epoch, training=False, bg_flag=bg_flag)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                logger.info(f"best average result of three metrics at epoch-{epoch}: {best_score:.4f}")
                save_checkpoint(model)
    logger.info(f"training finished, best epoch: {best_epoch}, best score: {best_score:.4f}")


if __name__ == "__main__":
    main()
