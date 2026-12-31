#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prepare_data.py — RISE data preparation (VCF + genetic map -> HDF5 -> model input)
=================================================================================

Required user inputs
--------------------
1. VCF with GP fields (.vcf or .vcf.gz):
   - Each record is parsed by its actual FORMAT: GP is used when present
     (e.g. GLIMPSE2 output), otherwise falls back to GT (hard calls converted to
     one-hot, with a notice that genotype uncertainty is lost); both can be mixed
     in the same file.
   - Only biallelic SNPs are accepted. If multiallelic sites, indels, duplicate
     physical positions, or malformed GP fields (not 3 numbers, NaN/inf, negative)
     are found, the entire file is rejected with an error; please preprocess first.
   - Missing genotypes (./.) are encoded as [1/3, 1/3, 1/3] (the model's missing-data
     convention, not filtered out).
   - This tool performs no biological QC (MAF, missingness rate, HWE, etc.);
     data quality is the user's responsibility.
2. Three-column genetic map (tab- or whitespace-separated): chr, pos, cumulative cM.
   - When a header is present, columns are identified by name (supports pos/chr/cM
     ordering and common spellings such as position/Genetic_Map).
   - Without a header, columns are parsed in the order chr, pos, cM.
   - The genome build must match the VCF (the RISE benchmark uses the GRCh37
     HapMap Phase II genetic map).

Recommendations on input sites
------------------------------
For whole-genome sequencing data, subsetting to the sites of the 1240K capture panel
is recommended. For high-density SNP arrays, provide all panel sites without MAF
filtering, because the model was trained on unfiltered sites and low-frequency
sites also carry relatedness information. If using a custom panel, evaluate model
performance on your own data first; if results are unsatisfactory, fine-tune the
model on your own data.

Output (out_dir directory layout, isomorphic to training data)
--------------------------------------------------------------
    out_dir/chromosome_{1..22}.h5
        genotype_probabilities  [n_samples, L_c, 3]  float32
        genetic_distances       [L_c]                float64  cumulative Morgans
        positions               [L_c]                int64    bp
        sample_names            [n_samples]          bytes

Internal unit convention: the genetic map file uses cM; the converter divides by 100
and stores cumulative Morgans (model code multiplies by 100 internally;
HapMap GRCh37 chromosome 1 total length is ~286 cM).

Usage
-----
    # 1. Convert (one-time, run from the repository root)
    rise-prepare convert --vcf in.vcf.gz --map genetic_map.txt --out my_data

    # 2. Inference (see inference/predict.py)
    rise-infer --data my_data --pairs pairs.txt
"""

import argparse
import gzip
import os
import sys

import h5py
import numpy as np

CHROMS = list(range(1, 23))
MISSING_GP = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


# ==========================================
# 1. Genetic map loading and interpolation
# ==========================================

def _open_text(path):
    """Open a plain or .gz-compressed file in text mode (chosen by filename suffix)."""
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path, 'r')


def _norm_chrom(s):
    """Strip whitespace and the leading 'chr' prefix (e.g. 'chr1' -> '1').
    Non-numeric names (X, Y, MT) are returned as-is so the caller's int() skips them."""
    s = str(s).strip()
    if s.lower().startswith('chr'):
        s = s[3:]
    return s


def load_genetic_map(path, chroms=CHROMS):
    """Read a 3-column genetic map -> {chrom(int): (pos float64[L], cM float64[L])}.

    With a header, columns are identified by name (case-insensitive, leading '#'
    ignored; accepts chr/chrom/chromosome, pos/position/bp/physical_position,
    cM/cm/genetic_map/genetic_map(cm)); without a header, columns are parsed as
    chr, pos, cM. Lines starting with '#' (other than the header) are ignored.

    Processing and validation rules:
    - Within each chromosome, rows are sorted ascending by physical position pos,
      and duplicate positions keep the first row (no error raised);
    - pos and cM must be numeric or the whole file is rejected; monotonicity of cM
      itself is enforced later in convert_to_h5 via np.maximum.accumulate;
    - Every chromosome listed in chroms must have non-empty entries in the map,
      otherwise ValueError is raised.
    """
    col_names = {'chr': ('chr', 'chrom', 'chromosome'),
                 'pos': ('pos', 'position', 'bp', 'physical_position'),
                 'cM': ('cm', 'genetic_map', 'genetic_map(cm)', 'cM'.lower())}
    raw = {c: [[], []] for c in CHROMS}
    header_seen = False
    with _open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            fields = line.split()
            lowered = [x.lower().lstrip('#') for x in fields]
            if not header_seen and any(x in col_names['cM'] or x == 'cm'
                                       for x in lowered):
                # Header row: locate indices of the three columns
                def _idx(cands):
                    for c in cands:
                        if c in lowered:
                            return lowered.index(c)
                    raise ValueError(f'Genetic map header is missing column {cands}: {line.strip()}')
                i_chr = _idx(col_names['chr'])
                i_pos = _idx(col_names['pos'])
                i_cm = _idx(col_names['cM'])
                header_seen = True
                continue
            if line.startswith('#'):
                continue
            if not header_seen:
                i_chr, i_pos, i_cm = 0, 1, 2
            try:
                c = int(_norm_chrom(fields[i_chr]))
                pos = float(fields[i_pos])
                cm = float(fields[i_cm])
            except (ValueError, IndexError):
                raise ValueError(f'Cannot parse genetic map line: {line.strip()}')
            if c in raw:
                raw[c][0].append(pos)
                raw[c][1].append(cm)
    out = {}
    for c, (ps, cms) in raw.items():
        if not ps:
            continue
        pos = np.asarray(ps, dtype=np.float64)
        cm = np.asarray(cms, dtype=np.float64)
        order = np.argsort(pos, kind='stable')
        pos, cm = pos[order], cm[order]
        dup = np.diff(pos) == 0
        if dup.any():
            keep = np.concatenate([[True], ~dup])
            pos, cm = pos[keep], cm[keep]
        out[c] = (pos, cm)
    missing = [c for c in chroms if c not in out]
    if missing:
        raise ValueError(f'Genetic map is missing chromosomes: {missing}')
    return out


def interpolate_cm(map_pos, map_cm, vcf_pos):
    """Linearly interpolate cumulative cM to VCF positions; positions beyond either end
    are clamped to the nearest map endpoint (flat extension, no extrapolation)."""
    return np.interp(vcf_pos, map_pos, map_cm)


# ==========================================
# 2. VCF parsing (pure Python, zero extra dependencies; .vcf / .vcf.gz)
# ==========================================

_GT_TO_IDX = {'0/0': 0, '0|0': 0, '0/1': 1, '0|1': 1, '1|0': 1,
              '1/1': 2, '1|1': 2}


def read_vcf(vcf_path, chroms=CHROMS):
    """Parse VCF -> ({chrom: (positions int64[L], GP float32[n, L, 3])}, sample_names).

    Parsed per record by its actual FORMAT: GP is used if present (3 values:
    P(0/0), P(0/1), P(1/1)), otherwise falls back to GT (hard calls to one-hot);
    the two may be mixed. Only biallelic SNPs are accepted: multiallelic sites,
    indels, duplicate physical positions, or malformed GP fields (not 3 numbers,
    NaN/inf, negative) raise an error and reject the entire file (no biological QC).
    Missing genotypes (./., all-missing GP, missing sample subfield) are encoded as
    [1/3, 1/3, 1/3].
    """
    chroms = set(chroms)
    sample_names = None
    modes_used = set()
    buffers = {c: ([], []) for c in chroms}        # chrom -> (pos_list, gp_rows)
    bad_multi, bad_indel = [], []

    with _open_text(vcf_path) as f:
        for line in f:
            if line.startswith('##'):
                continue
            if line.startswith('#CHROM'):
                sample_names = line.rstrip('\n').split('\t')[9:]
                continue
            if line.startswith('#'):
                continue
            fields = line.rstrip('\n').split('\t')
            try:
                c = int(_norm_chrom(fields[0]))
            except ValueError:
                continue
            if c not in chroms:
                continue
            pos = int(fields[1])
            ref, alt = fields[3], fields[4]
            if ',' in alt:
                bad_multi.append(f'{c}:{pos}')
                continue
            if len(ref) != 1 or len(alt) != 1:
                bad_indel.append(f'{c}:{pos}')
                continue
            fmt = fields[8].split(':')
            # Choose per record by actual FORMAT (GP preferred, GT fallback, mixing allowed)
            if 'GP' in fmt:
                key = 'GP'
            elif 'GT' in fmt:
                key = 'GT'
            else:
                raise ValueError(
                    f'FORMAT field at {fields[0]}:{fields[1]} has neither GP nor GT; '
                    f'cannot extract genotype (FORMAT={fields[8]})')
            modes_used.add(key)
            ki = fmt.index(key)
            row = np.empty((len(sample_names), 3), dtype=np.float32)
            for s, val in enumerate(fields[9:]):
                sub = val.split(':')
                v = sub[ki] if ki < len(sub) else '.'   # missing subfield treated as missing genotype
                if key == 'GP':
                    if v in ('.', '.,.,.'):
                        row[s] = MISSING_GP
                        continue
                    parts = v.split(',')
                    if len(parts) != 3:
                        raise ValueError(
                            f'GP field must have 3 probabilities, got {len(parts)}: '
                            f'{c}:{pos} sample {sample_names[s]}: {v}')
                    try:
                        gp_vals = (float(parts[0]), float(parts[1]),
                                   float(parts[2]))
                    except ValueError:
                        raise ValueError(
                            f'Cannot parse GP field: {c}:{pos} '
                            f'sample {sample_names[s]}: {v}')
                    if not np.isfinite(gp_vals).all() or min(gp_vals) < 0.0:
                        raise ValueError(
                            f'GP field contains invalid values (NaN/inf/negative): {c}:{pos} '
                            f'sample {sample_names[s]}: {v}')
                    row[s] = gp_vals
                else:
                    idx = _GT_TO_IDX.get(v)
                    if idx is None:
                        row[s] = MISSING_GP
                    else:
                        row[s] = 0.0
                        row[s, idx] = 1.0
            buffers[c][0].append(pos)
            buffers[c][1].append(row)

    if sample_names is None:
        raise ValueError('VCF is missing the #CHROM header line')
    if bad_multi or bad_indel:
        msg = []
        if bad_multi:
            msg.append(f'{len(bad_multi)} multiallelic site(s)')
        if bad_indel:
            msg.append(f'{len(bad_indel)} indel(s)')
        raise ValueError(
            'VCF contains sites not supported by the model: ' + '; '.join(msg) +
            '. Please filter to biallelic SNPs first.')

    out = {}
    for c in chroms:
        pos_list, rows = buffers[c]
        if not pos_list:
            continue
        pos = np.asarray(pos_list, dtype=np.int64)
        gp = np.stack(rows, axis=1)                    # [n, L, 3]
        order = np.argsort(pos, kind='stable')
        pos, gp = pos[order], gp[:, order]
        dup = np.diff(pos) == 0
        if dup.any():
            raise ValueError(
                f'Chromosome {c} in VCF has {int(dup.sum())} duplicate physical position(s); '
                f'please deduplicate first (keep one record per position).')
        out[c] = (pos, gp)
    n_sites = sum(len(v[0]) for v in out.values())
    mode_str = '+'.join(sorted(modes_used)) if modes_used else 'GT'
    print(f'VCF parsing complete: mode={mode_str}, total biallelic SNPs={n_sites}')
    if 'GT' in modes_used:
        print('Note: hard-call genotype (GT) records are present, which lose genotype uncertainty; '
              'for low-coverage data, imputed GP probabilities (e.g. GLIMPSE2 output) are recommended.')
    return out, sample_names


# ==========================================
# 3. Main conversion pipeline: VCF + genetic map -> HDF5
# ==========================================

def convert_to_h5(vcf_path, map_path, out_dir, chroms=CHROMS):
    """Main conversion: write VCF GP + interpolated genetic distances to per-chromosome HDF5.

    Args:
        vcf_path: Input VCF path (.vcf or .vcf.gz).
        map_path: Three-column genetic map path (cumulative cM).
        out_dir:  Output HDF5 directory (created if absent; existing chromosome_{c}.h5 overwritten).
        chroms:   Chromosomes to convert, default 1..22.
    Per chromosome: interpolate to cM -> divide by 100 to Morgans -> np.maximum.accumulate
    to enforce non-decreasing values -> write the four datasets genotype_probabilities /
    genetic_distances / positions / sample_names (see header schema).

    Notes:
    - Passing a subset of chromosomes (debugging only) leaves the remaining chromosome files
      absent from out_dir, so the result cannot be passed directly to PairDataset / predict.py
      (which by default require all 1..22);
    - If any chromosome in chroms has no sites in the genetic map or VCF, ValueError is raised;
    - Soft check after conversion: a total genome span outside 2800-3600 cM only prints a warning
      and does not abort, helping flag genetic-map build mismatch or wrong units (bp or Morgan).
    """
    os.makedirs(out_dir, exist_ok=True)
    gmap = load_genetic_map(map_path, chroms)
    vcf_data, sample_names = read_vcf(vcf_path, chroms)

    missing = [c for c in chroms if c not in vcf_data]
    if missing:
        raise ValueError(f'Chromosomes {missing} in VCF have no usable sites')

    sn_arr = np.array([s.encode('utf-8') for s in sample_names])
    total_cm = 0.0
    print(f'{"chr":>4} {"sites":>10} {"span (cM)":>10}')
    for c in chroms:
        pos, gp = vcf_data[c]
        map_pos, map_cm = gmap[c]
        cm = interpolate_cm(map_pos, map_cm, pos.astype(np.float64))
        dist = np.maximum.accumulate(cm / 100.0)       # cM -> Morgans, non-decreasing
        with h5py.File(os.path.join(out_dir, f'chromosome_{c}.h5'), 'w') as h5:
            h5.create_dataset('genotype_probabilities', data=gp.astype(np.float32),
                              compression='gzip', compression_opts=4)
            h5.create_dataset('genetic_distances', data=dist)
            h5.create_dataset('positions', data=pos)
            h5.create_dataset('sample_names', data=sn_arr)
        span = dist[-1] * 100.0
        total_cm += span
        print(f'{c:>4} {len(pos):>10} {span:>10.2f}')
    print(f'Total span: {total_cm:.1f} cM ({len(sample_names)} samples)')
    if not 2800.0 <= total_cm <= 3600.0:
        print('WARNING: total genome span falls outside the normal range of 2800-3600 cM; '
              'please check that the genetic map build matches the VCF and the unit is cM.')
    print(f'Conversion complete -> {out_dir}')


# ==========================================
# 4. Model input reading (inference side)
# ==========================================

def _calculate_ibs(gp1, gp2):
    """6-channel IBS joint probabilities [L, 6] (identical line by line to train.py):
    ch0=00/11+11/00, ch1=00/01+01/00, ch2=01/11+11/01,
    ch3=00/00, ch4=01/01, ch5=11/11."""
    L = gp1.shape[0]
    probs = np.zeros((L, 6), dtype=np.float32)
    probs[:, 0] = gp1[:, 0] * gp2[:, 2] + gp1[:, 2] * gp2[:, 0]
    probs[:, 1] = gp1[:, 0] * gp2[:, 1] + gp1[:, 1] * gp2[:, 0]
    probs[:, 2] = gp1[:, 1] * gp2[:, 2] + gp1[:, 2] * gp2[:, 1]
    probs[:, 3] = gp1[:, 0] * gp2[:, 0]
    probs[:, 4] = gp1[:, 1] * gp2[:, 1]
    probs[:, 5] = gp1[:, 2] * gp2[:, 2]
    return probs


def make_model_input(gp1_list, gp2_list, dist_list):
    """In-memory arrays -> model input dict (batch size = 1).
    All three arguments are 22-element lists: gp [L_c, 3], dist [L_c] (cumulative Morgans)."""
    import torch
    ibs, dist = [], []
    for c in range(len(gp1_list)):
        n = min(len(gp1_list[c]), len(gp2_list[c]), len(dist_list[c]))
        ibs.append(torch.FloatTensor(
            _calculate_ibs(gp1_list[c][:n], gp2_list[c][:n]).T).unsqueeze(0))
        dist.append(torch.FloatTensor(dist_list[c][:n]).unsqueeze(0))
    return {'ibs': ibs, 'genetic_dist': dist}


class PairDataset:
    """Read sample pairs from an HDF5 directory by sample name and yield model input dicts.
    Not a torch.utils.data.Dataset subclass, but supports __len__ / __getitem__ so
    predict.py can iterate over it by index.

    h5_dir must contain all chromosome_{1..22}.h5 files (schema in module docstring).
    genetic_distances is assumed shared across all samples on a chromosome (one vector
    per file); both members of each pair come from the same h5_dir, so L_c is identical
    across pairs and inputs can be stacked directly into batches.
    __getitem__(i) -> (data_dict, (name1, name2))
    data_dict = {'ibs': [22 x [1,6,L_c]], 'genetic_dist': [22 x [1,L_c]]}
    (ordered by chromosomes 1..22; ibs float32, genetic_dist float32 in Morgans.)
    """

    def __init__(self, h5_dir, pairs):
        """Open 22 read-only HDF5 handles and pre-resolve pair sample indices.

        Validates immediately: all 22 files exist (FileNotFoundError otherwise) and all
        sample names appearing in pairs exist in sample_names (ValueError otherwise).
        An empty pairs list is allowed (e.g. predict.py temporarily instantiates it
        just to read sample_names).
        """
        import torch  # noqa: F401 (kept for type consistency; conversion is in make_model_input)
        self.h5_dir = h5_dir
        self.pairs = [(str(a), str(b)) for a, b in pairs]
        files = {c: os.path.join(h5_dir, f'chromosome_{c}.h5') for c in CHROMS}
        for c, p in files.items():
            if not os.path.exists(p):
                raise FileNotFoundError(f'HDF5 file not found: {p}')
        self.h5 = {c: h5py.File(p, 'r') for c, p in files.items()}
        # Assumes sample order is identical across chromosomes; build name->row map from chr 1
        self.sample_names = [s.decode('utf-8')
                             for s in self.h5[1]['sample_names'][:]]
        idx = {n: i for i, n in enumerate(self.sample_names)}
        missing = sorted({n for pair in self.pairs for n in pair}
                         - set(self.sample_names))
        if missing:
            raise ValueError(
                f'Sample names not found in data: {missing} (dataset has {len(self.sample_names)} samples)')
        self.pairs_idx = [(idx[a], idx[b]) for a, b in self.pairs]

    def __len__(self):
        """Total number of sample pairs."""
        return len(self.pairs)

    def __getitem__(self, i):
        """Read chromosome 1..22 GPs for pair i and convert to a model input dict.

        Returns (data_dict, (name1, name2)): data_dict is unstacked (batch dim = 1);
        combining multiple pairs into a batch is done by predict.py's stack_batch.
        If GP and genetic_distances lengths differ, make_model_input truncates to the
        minimum length.
        """
        ia, ib = self.pairs_idx[i]
        gp1_l, gp2_l, dist_l = [], [], []
        for c in CHROMS:
            h5 = self.h5[c]
            gp1 = h5['genotype_probabilities'][ia]
            gp2 = h5['genotype_probabilities'][ib]
            dist = h5['genetic_distances'][:]
            gp1_l.append(gp1)
            gp2_l.append(gp2)
            dist_l.append(dist)
        return make_model_input(gp1_l, gp2_l, dist_l), self.pairs[i]

    def positions(self):
        """Physical positions per chromosome (22-element list of int64 [L_c], or None when absent).

        Used by predict.py in --dense-out mode to map bin boundary indices to physical bp positions.
        """
        out = []
        for c in CHROMS:
            if 'positions' in self.h5[c]:
                out.append(self.h5[c]['positions'][:])
            else:
                out.append(None)
        return out

    def __del__(self):
        """Best-effort cleanup closing open HDF5 handles (ignores already-closed/shutdown errors)."""
        if hasattr(self, 'h5'):
            for f in self.h5.values():
                try:
                    f.close()
                except Exception:
                    pass


# ==========================================
# 5. CLI
# ==========================================

def main():
    p = argparse.ArgumentParser(description='RISE data preparation')
    sub = p.add_subparsers(dest='cmd', required=True)
    pc = sub.add_parser('convert', help='Convert VCF + genetic map to HDF5')
    pc.add_argument('--vcf', required=True, help='Input .vcf/.vcf.gz with GP (or GT) fields')
    pc.add_argument('--map', required=True, help='Three-column genetic map (chr pos cM)')
    pc.add_argument('--out', required=True, help='Output HDF5 directory')
    pc.add_argument('--chroms', type=int, nargs='+', default=CHROMS,
                    help='Convert only the specified chromosomes (default 1..22; for debugging)')
    args = p.parse_args()

    if args.cmd == 'convert':
        # --chroms defaults to 1..22; a subset converts only those chromosomes (others not written)
        convert_to_h5(args.vcf, args.map, args.out, args.chroms)


if __name__ == '__main__':
    main()
