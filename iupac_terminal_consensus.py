#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
iupac_terminal_consensus.py
===========================

Derive an IUPAC consensus sequence from the first (or last) N nucleotides of
every sequence in a cleaned multiple-sequence alignment.

This automates the "extract first/last 50 nt and make an IUPAC consensus
covering >95 % of sequences, ignoring gaps" step of the MiMB dengue
whole-genome sequencing protocol (Subheading 3.4, design of terminal primers).

How a position is called
------------------------
At each alignment column the A/C/G/T composition is counted over all
non-gap characters. Bases are ranked by frequency and the smallest set of
bases whose cumulative frequency reaches the threshold (default 0.95,
i.e. 95 % of the sequences) is encoded as the corresponding IUPAC symbol:

    1 base   A  C  G  T
    2 bases  R (A/G)  Y (C/T)  S (G/C)  W (A/T)  K (G/T)  M (A/C)
    3 bases  B (C/G/T)  D (A/G/T)  H (A/C/T)  V (A/C/G)
    4 bases  N

Gaps ("-", ".") are ignored: they are removed from the denominator, so a
sequence with a gap at a position does not dilute the nucleotide frequencies.
IUPAC ambiguity codes in the input (R, Y, N, ...) are expanded into their
constituent bases with fractional weights (e.g. R -> 0.5 A + 0.5 G);
unrecognised characters are ignored and counted so that they can be reported.

Outputs
-------
* consensus sequence printed to stdout (FASTA)
* optional per-position table (--table)
* optional files with --out-prefix: <prefix>.consensus.fasta and
  <prefix>.positions.tsv

Examples
--------
    # 5' end, first 50 nt, default 95 % threshold
    python3 iupac_terminal_consensus.py cleaned_alignment.fasta

    # 3' end, last 50 nt, plus its reverse complement (for the reverse primer)
    python3 iupac_terminal_consensus.py cleaned_alignment.fasta \
        --end last --length 50 --revcomp --out-prefix denv2_3prime

    # inspect the per-position base composition
    python3 iupac_terminal_consensus.py cleaned_alignment.fasta --table
"""

from __future__ import annotations

import argparse
import gzip
import sys
from typing import Dict, Iterable, List, Tuple

BASES = ("A", "C", "G", "T")

# IUPAC symbol -> set of bases it represents
IUPAC_SETS = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "GC", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG",
    "N": "ACGT",
}
SET_TO_CODE = {frozenset(v): k for k, v in IUPAC_SETS.items()}

# per-character contributions of an input sequence
EXPANSION = {
    "A": {"A": 1.0}, "C": {"C": 1.0}, "G": {"G": 1.0}, "T": {"T": 1.0},
    "R": {"A": 0.5, "G": 0.5}, "Y": {"C": 0.5, "T": 0.5},
    "S": {"G": 0.5, "C": 0.5}, "W": {"A": 0.5, "T": 0.5},
    "K": {"G": 0.5, "T": 0.5}, "M": {"A": 0.5, "C": 0.5},
    "B": {"C": 1 / 3, "G": 1 / 3, "T": 1 / 3},
    "D": {"A": 1 / 3, "G": 1 / 3, "T": 1 / 3},
    "H": {"A": 1 / 3, "C": 1 / 3, "T": 1 / 3},
    "V": {"A": 1 / 3, "C": 1 / 3, "G": 1 / 3},
    "N": {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25},
}
GAP_CHARS = "-."

COMP = str.maketrans("ACGTacgtRYSWKMBDHVNryswkmbdhvn",
                     "TGCAtgcaYRSWMKVHDBNyrswmkvhdbn")


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def open_text(path: str):
    """Open plain or gzipped text."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def read_fasta(path: str) -> List[Tuple[str, str]]:
    """Read FASTA; return [(full header, uppercase sequence without whitespace)]."""
    records: List[Tuple[str, str]] = []
    header = None
    parts: List[str] = []
    with open_text(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(parts).upper()))
                header = line[1:].strip()
                parts = []
            else:
                if header is None:
                    raise ValueError("not a FASTA file (sequence before first '>')")
                parts.append("".join(line.split()))
    if header is not None:
        records.append((header, "".join(parts).upper()))
    if not records:
        raise ValueError("no sequences found")
    return records


# --------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------
def call_position(slice_chars: Iterable[str], threshold: float):
    """Return (iupac_code, coverage, counts, n_gap, n_amb, n_bad)."""
    counts = {b: 0.0 for b in BASES}
    n_gap = n_amb = n_bad = 0
    for ch in slice_chars:
        if ch in GAP_CHARS:
            n_gap += 1
        elif ch in EXPANSION:
            for b, f in EXPANSION[ch].items():
                counts[b] += f
            if ch not in BASES:
                n_amb += 1
        else:
            n_bad += 1

    total = sum(counts.values())
    if total == 0:                      # column is all gaps
        return "N", 0.0, counts, n_gap, n_amb, n_bad

    ranked = sorted(BASES, key=lambda b: (-counts[b], b))
    chosen: List[str] = []
    acc = 0.0
    for b in ranked:
        if counts[b] == 0 and chosen:
            break
        chosen.append(b)
        acc += counts[b]
        if acc / total >= threshold:
            break

    return SET_TO_CODE[frozenset(chosen)], acc / total, counts, n_gap, n_amb, n_bad


def terminal_consensus(records, length: int, end: str, threshold: float):
    """Slice the alignment and call every position.

    Returns (consensus, rows, n_sequences, length).
    ``end`` is "first" or "last"; slicing is on alignment columns, so gap
    characters inside the slice stay aligned and are simply not counted.
    """
    shortest = min(len(s) for _, s in records)
    if shortest < length:
        raise SystemExit(
            "error: the shortest sequence has only %d columns, fewer than --length %d"
            % (shortest, length))

    slices = [s[:length] if end == "first" else s[-length:] for _, s in records]

    rows = []
    consensus = []
    for i in range(length):
        chars = [sl[i] for sl in slices]
        code, cov, counts, n_gap, n_amb, n_bad = call_position(chars, threshold)
        consensus.append(code)
        rows.append({
            "pos": i + 1,
            "code": code,
            "coverage": cov,
            "A": counts["A"], "C": counts["C"], "G": counts["G"], "T": counts["T"],
            "gap": n_gap, "amb": n_amb, "bad": n_bad,
        })
    return "".join(consensus), rows, len(records), length


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def write_outputs(prefix: str, name: str, consensus: str, rows, args):
    with open(prefix + ".consensus.fasta", "w", encoding="utf-8") as fh:
        fh.write(">%s end=%s len=%d threshold=%s\n" %
                 (name, args.end, len(consensus), args.threshold))
        for i in range(0, len(consensus), 60):
            fh.write(consensus[i:i + 60] + "\n")

    with open(prefix + ".positions.tsv", "w", encoding="utf-8") as fh:
        fh.write("pos\tiupac\tcoverage\tA\tC\tG\tT\tgap\tamb\tbad\n")
        for r in rows:
            fh.write("%d\t%s\t%.4f\t%.2f\t%.2f\t%.2f\t%.2f\t%d\t%d\t%d\n" % (
                r["pos"], r["code"], r["coverage"],
                r["A"], r["C"], r["G"], r["T"], r["gap"], r["amb"], r["bad"]))


def print_table(rows):
    print("pos\tiupac\tcov\tA\tC\tG\tT\tgap\tamb")
    for r in rows:
        print("%d\t%s\t%.3f\t%.1f\t%.1f\t%.1f\t%.1f\t%d\t%d" % (
            r["pos"], r["code"], r["coverage"],
            r["A"], r["C"], r["G"], r["T"], r["gap"], r["amb"]))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(
        description="IUPAC consensus of the first/last N nt of an alignment, "
                    "ignoring gaps (default: first 50 nt, 95%% threshold).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("alignment", help="aligned FASTA (plain or .gz); gaps are ignored")
    p.add_argument("--end", choices=("first", "last"), default="first",
                   help="take the first or the last N alignment columns")
    p.add_argument("-n", "--length", type=int, default=50,
                   help="number of terminal nucleotides (columns)")
    p.add_argument("-t", "--threshold", type=float, default=0.95,
                   help="fraction of (non-gap) sequences the IUPAC call must cover")
    p.add_argument("--revcomp", action="store_true",
                   help="also print the reverse complement of the consensus "
                        "(use with --end last to obtain the reverse primer)")
    p.add_argument("--table", action="store_true",
                   help="print the per-position base composition table")
    p.add_argument("--out-prefix", metavar="PREFIX",
                   help="write PREFIX.consensus.fasta and PREFIX.positions.tsv")
    p.add_argument("--name", default=None,
                   help="name used in the output FASTA header (default: input file name)")
    args = p.parse_args(argv)

    if not 0.0 < args.threshold <= 1.0:
        p.error("--threshold must be in (0, 1]")
    if args.length <= 0:
        p.error("--length must be a positive integer")

    records = read_fasta(args.alignment)
    consensus, rows, n_seq, length = terminal_consensus(
        records, args.length, args.end, args.threshold)

    name = args.name or args.alignment.rsplit("/", 1)[-1].split(".fa")[0]
    label = "5' end" if args.end == "first" else "3' end"

    print("# sequences           : %d" % n_seq)
    print("# terminal segment   : %s, %d columns" % (label, length))
    print("# threshold          : >= %.3f of non-gap characters per position" % args.threshold)
    n_N = consensus.count("N")
    n_amb = sum(1 for c in consensus if c not in "ACGT")
    print("# ambiguous positions: %d (of which N: %d)" % (n_amb, n_N))

    if args.table:
        print_table(rows)
        print()

    print(">%s_iupac_%s%d" % (name, args.end, length))
    for i in range(0, len(consensus), 60):
        print(consensus[i:i + 60])

    if args.revcomp:
        print(">%s_iupac_%s%d_revcomp" % (name, args.end, length))
        rc = revcomp(consensus)
        for i in range(0, len(rc), 60):
            print(rc[i:i + 60])

    if args.out_prefix:
        write_outputs(args.out_prefix, name, consensus, rows, args)
        print("\n# wrote %s.consensus.fasta and %s.positions.tsv" %
              (args.out_prefix, args.out_prefix), file=sys.stderr)


if __name__ == "__main__":
    main()
