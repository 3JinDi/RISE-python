#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
predict.py — RISE relatedness inference
=======================================

Input:  HDF5 directory produced by `prepare_data.py convert` + sample pairs to test.
Outputs (two kinds of result files by default):
        1. Classification CSV (--out, default predictions.csv): one row per pair with
           sample names, predicted class (0-8 and label), and 9-class softmax probabilities.
        2. Per-bin IBD state NPZ (--dense-out DIR, default directory ./ibd_states):
           one compressed NPZ per pair named '<sample1>__<sample2>.npz', with
           chr{c}_result of shape [N_c, 1] holding argmax states (0=IBD0, 1=IBD1, 2=IBD2)
           and bin coordinates. Pass --dense-out "" to disable IBD state export.

Classes: 0=unrelated, 1=PO, 2=FS, 3-8=2nd-7th degree.

Usage:
    rise-infer --data my_data --pairs pairs.txt
    rise-infer --data my_data --pair SAMPLE_A SAMPLE_B
    rise-infer --data my_data --all --out predictions.csv --dense-out ibd_states/

Notes:
    - Weights default to RISE.pth bundled inside the rise_ibd package (bare state_dict,
      not a full training checkpoint containing 'model_state_dict').
    - Bin size at inference adapts per chromosome to marker density (~1 cM bins);
      adjacent bins overlap by 1 site. Do not hardcode fixed site-width bins when
      interpreting IBD state arrays.
"""

import argparse
import itertools
import os
import sys

import numpy as np
import torch

from rise_ibd.model import create_ibs_mamba_model, adaptive_bin_size, _bin_edge_indices
from rise_ibd.inference.prepare_data import PairDataset, CHROMS

# Index i corresponds to model class label i (0..8); names appear in CSV column suffixes p_*
CLASS_LABELS = ['unrelated', 'PO', 'FS', '2nd', '3rd', '4th', '5th', '6th',
                '7th']
FALLBACK_BIN_SIZE = 128      # matches fallback value in model.py MambaChromosomeEncoder


# ==========================================
# 1. Model loading and batch/coordinate helpers
# ==========================================

def load_model(weights_path, device):
    """Build the model with its fixed default architecture and load pure weights.

    Expects weights_path to contain a bare state_dict mapping parameter names to
    tensors (as in RISE.pth); full training checkpoints wrapped under
    'model_state_dict' are not unwrapped here. Loads with strict=True so missing or
    unexpected keys fail loudly, moves to `device`, and sets eval() mode.

    Returns:
        IBSMambaNet: model in eval mode on `device`.
    """
    model = create_ibs_mamba_model().to(device)
    sd = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def read_pairs(args, sample_names):
    """Resolve sample pairs from exactly one CLI source.

    Precedence is --pair A B > --all > --pairs FILE (the three are mutually
    exclusive in argparse). In the file, each non-empty, non-'#' line holds two
    sample names separated by whitespace or commas.

    Args:
        args: parsed argparse namespace with .pair, .all, .pairs.
        sample_names: all sample names available in the dataset (used by --all).

    Returns:
        list[tuple[str, str]]: ordered list of (name1, name2) pairs.
    """
    if args.pair:
        return [(args.pair[0], args.pair[1])]
    if args.all:
        pairs = list(itertools.combinations(sample_names, 2))
        print(f'--all: {len(sample_names)} samples -> {len(pairs)} pairs')
        return pairs
    pairs = []
    with open(args.pairs, 'r', encoding='utf-8') as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) != 2:
                raise ValueError(f'{args.pairs} line {ln} must contain exactly two sample names: '
                                 f'{line}')
            pairs.append((parts[0], parts[1]))
    return pairs


def stack_batch(items):
    """Merge B single-pair model input dicts into one batch-size-B model input.

    Precondition: all items must have the same site count L_c on each chromosome
    (guaranteed when all pairs come from the same HDF5 directory via PairDataset),
    because concatenation is done directly along dim 0 with no padding.
    Each item's 'ibs' entry is [1, 6, L_c] and 'genetic_dist' is [1, L_c].
    """
    return {'ibs': [torch.cat([d['ibs'][c] for d in items], dim=0)
                    for c in range(len(items[0]['ibs']))],
            'genetic_dist': [torch.cat([d['genetic_dist'][c] for d in items],
                                       dim=0)
                             for c in range(len(items[0]['genetic_dist']))]}


def dense_bin_coords(dist_list, prob_list, pos_list):
    """Reconstruct the 1 cM bin coordinates behind dense['ibd_prob'] outputs.

    Recomputes the adaptive bin width per chromosome using the exact same
    adaptive_bin_size call and _bin_edge_indices rule as MambaChromosomeEncoder,
    so bin boundaries match the model's internal bins (adjacent bins overlap by
    1 site; starts/ends index into the site axis).

    Args:
        dist_list: batch genetic_dist list of 22 tensors [B, L_c] (Morgans).
        prob_list: dense['ibd_prob'], list of 22 tensors [B, N_c, 3] (only N_c read).
        pos_list:  22-element list of physical bp position arrays [L_c] (or None).

    Returns:
        dict keyed by **0-based chromosome index ci = 0..21** (ci=0 corresponds to
        chromosome 1). Value is a tuple (lo_m, hi_m, pos_lo, pos_hi), each a 1D array
        of length N_c (or None for pos_lo/pos_hi when pos_list[c] is None):
            lo_m, hi_m: bin start/end in cumulative Morgans (taken from batch row 0,
                        valid because genetic_dist is shared across batch samples);
            pos_lo, pos_hi: bin start/end physical positions in bp.
    """
    coords = {}
    for c in range(len(prob_list)):
        dist = dist_list[c]
        B, L = dist.shape
        N = prob_list[c].shape[1]
        bs, _ = adaptive_bin_size(dist.cpu(), target_cM=1.0, bin_mode='exact')
        if bs is None:
            bs = FALLBACK_BIN_SIZE
        starts, ends, _ = _bin_edge_indices(L, bs, num_bins=N)
        d = dist[0].cpu().numpy()
        pos = pos_list[c]
        coords[c] = (d[starts], d[ends],
                     None if pos is None else pos[starts],
                     None if pos is None else pos[ends])
    return coords


# ==========================================
# 2. Inference CLI
# ==========================================

def main():
    """CLI entry point: load weights, read pairs, run batched inference, write CSV (+ optional NPZ)."""
    p = argparse.ArgumentParser(description='RISE relatedness inference')
    p.add_argument('--data', default='./my_data',
                   help='HDF5 output directory produced by prepare_data.py convert')
    p.add_argument('--weights',
                   default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights', 'RISE.pth'),
                   help='Model weights state_dict (default: bundled weights/RISE.pth inside rise_ibd package)')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--pairs', help='Pair list file: two sample names per line')
    src.add_argument('--pair', nargs=2, metavar=('A', 'B'), help='Single sample pair')
    src.add_argument('--all', action='store_true',
                     help='All pairwise combinations of samples in the dataset')
    p.add_argument('--out', default='predictions.csv', help='Output CSV path')
    p.add_argument('--device', default='auto', help='auto / cpu / cuda')
    p.add_argument('--batch-size', type=int, default=1,
                   help='Number of sample pairs per inference step (can be increased on GPU; default 1)')
    p.add_argument('--dense-out', default='ibd_states',
                   help='Directory to export per-pair per-bin IBD state NPZ files (default: ./ibd_states; pass "" to disable)')
    args = p.parse_args()

    # Resolve compute device ('auto' prefers CUDA when available, else CPU)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_model(args.weights, device)

    # Build a temporary PairDataset with an empty pair list only to obtain sample_names;
    # del probe releases it (PairDataset.__del__ closes the opened HDF5 handles).
    probe = PairDataset(args.data, [])
    sample_names = probe.sample_names
    del probe
    pairs = read_pairs(args, sample_names)
    ds = PairDataset(args.data, pairs)
    # Physical positions are only needed to label exported bin coordinates in bp
    pos_list = ds.positions() if args.dense_out else None

    header = ['sample1', 'sample2', 'pred_class', 'pred_label'] + \
             [f'p_{lab}' for lab in CLASS_LABELS]
    rows = []
    n_done = 0
    with torch.no_grad():
        for s in range(0, len(ds), args.batch_size):
            items, names = [], []
            for i in range(s, min(s + args.batch_size, len(ds))):
                data, nm = ds[i]
                items.append(data)
                names.append(nm)
            batch = stack_batch(items)
            model_in = {'ibs': [t.to(device) for t in batch['ibs']],
                        'genetic_dist': [t.to(device)
                                         for t in batch['genetic_dist']]}
            if args.dense_out:
                B = len(items)
                # model.forward only returns dense_dict when BOTH return_dense=True and the
                # 'ibd_seg' key exist in the input. 'ibd_seg' is used solely to build training
                # soft labels (ibd_soft / ibd_aux), never to compute ibd_prob or logits, so
                # passing empty zero-shaped placeholder intervals [0, 3] does NOT affect
                # the predicted posterior tracks or classification results at all.
                model_in['ibd_seg'] = [
                    [np.zeros((0, 3), dtype=np.float32)
                     for _ in range(22)] for _ in range(B)]
                logits, _, dense = model(model_in, return_dense=True)
                # dense['ibd_prob'][ci] has shape [B, N_ci, 3] ordered as [IBD0, IBD1, IBD2]
                coords = dense_bin_coords(batch['genetic_dist'],
                                          dense['ibd_prob'], pos_list)
                os.makedirs(args.dense_out, exist_ok=True)
                for b, (a, bb) in enumerate(names):
                    # One compressed NPZ per pair named '<name1>__<name2>.npz';
                    # keys use 1-based chromosome numbers chr1..chr22, while coords is 0-based.
                    out_npz = {}
                    for ci, c in enumerate(CHROMS):
                        lo, hi, plo, phi = coords[ci]
                        # Per-bin argmax over [IBD0, IBD1, IBD2] -> [N_c, 1] integer state (0/1/2)
                        ibd_result = dense['ibd_prob'][ci][b].argmax(dim=-1) \
                            .unsqueeze(-1).to(torch.int64).cpu().numpy()
                        out_npz[f'chr{c}_result'] = ibd_result
                        out_npz[f'chr{c}_bin_lo_morgan'] = lo
                        out_npz[f'chr{c}_bin_hi_morgan'] = hi
                        if plo is not None:
                            out_npz[f'chr{c}_bin_lo_bp'] = plo
                            out_npz[f'chr{c}_bin_hi_bp'] = phi
                    np.savez_compressed(
                        os.path.join(args.dense_out, f'{a}__{bb}.npz'),
                        **out_npz)
            else:
                # model returns (logits, grade_embedding); take logits [B, 9]
                logits = model(model_in)[0]
            # Softmax -> [B, 9] numpy array; pred_class = argmax over class indices 0..8
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            preds = probs.argmax(axis=1)
            for b, (a, bb) in enumerate(names):
                # CSV row: sample1, sample2, pred_class, pred_label, p_<label> (4 decimals)
                rows.append([a, bb, str(int(preds[b])),
                             CLASS_LABELS[preds[b]]] +
                            [f'{x:.4f}' for x in probs[b]])
            n_done += len(items)
            print(f'\rCompleted {n_done}/{len(ds)} pairs', end='', flush=True)
    print()

    # Write results as UTF-8 CSV via the standard csv module (handles quoting cleanly)
    import csv
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f'Results written to {args.out} ({len(rows)} pairs)')
    if args.dense_out:
        print(f'Per-bin IBD results exported to {args.dense_out}')


if __name__ == '__main__':
    main()
