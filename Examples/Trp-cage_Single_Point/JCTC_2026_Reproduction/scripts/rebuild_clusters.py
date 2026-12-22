#!/usr/bin/env python
"""Rebuild the Trp-cage EWF clusters (HF, then cluster_NNN.h5 per fragment) with the driver's DUMP worker.

The stored JCTC 2026 data keeps no cluster integrals and no mean field. This script rebuilds them
with the repository's own driver (Source/EWF-CI_Geom_Opt_HPC.py, unmodified), from the
GPU_SBD_Tight_Davidson_July_2026 config and structure of the conformer:

    python rebuild_clusters.py folded|unfolded <out dir> (--hf gpu|cpu | --hf-from DIR)
        [--hf-only] [--frags 0,111] [--workdir-name jobs_EWF] [--source DIR]
        [--launcher "PREFIX" [--parallel N] | --print-commands] [--python EXE]

Steps:

1. Writes <out dir>/config.yaml: GPU_SBD_Tight_Davidson_July_2026/<conf>/config.yaml with
   calculation.workdir = <out dir>/<workdir name> (absolute), calculation.restart false,
   calculation.geometry_file the absolute path of the structure file, and hf.gpu as given
   (--hf gpu: true; --hf cpu and --hf-from: false). The driver's load_config appends "_EWF" to a
   workdir path without "ewf" in it (case-insensitive, anywhere in the path); the default name
   jobs_EWF already has it, and the script prints and uses the workdir load_config returns.
2. The HF, once. --hf gpu|cpu runs it with the driver's build_mol_and_mf(cfg, write_chk=True),
   which writes <workdir>/hf.chk and hf_npy/ (gpu needs gpu4pyscf); it fails if the SCF did not
   converge. --hf-from DIR copies DIR/hf.chk and DIR/hf_npy into the workdir (nothing is copied
   when DIR is the workdir) and loads them as a DUMP worker does (build_mol_and_mf(cfg,
   write_chk=False)); it fails unless the loaded orbitals are those of hf.chk, i.e. the HF was
   reused and not rerun. The shipped results used the GPU HF (gpu4pyscf); a CPU HF gives a
   different hf.chk. --hf-only stops here (e.g. to run the HF on a GPU node and the DUMP
   elsewhere, then call again with --hf-from <workdir>).
3. The number of fragments (the driver's discover_n_fragments) and the DUMP of every fragment
   (or of --frags), in one of two ways:
   (a) default: in this process, the driver's run_dump_worker(i, cfg) for each fragment in turn;
       each worker reuses hf.chk (its "[HF] worker: reused" line is required), and the time and
       the peak resident memory of the process are printed after each fragment;
   (b) --launcher "PREFIX": one command per fragment,
           PREFIX <python> <Source>/EWF-CI_Geom_Opt_HPC.py --config <out>/config.yaml --mode dump --frag-idx i
       run from <out dir>, up to --parallel at a time, each logged to <out>/dump_logs/dump_NNN.log
       (which must have the worker's HF reuse line). PREFIX must block until the fragment is
       done (e.g. "srun -n 1 -c 8", or "env" for a plain local run); a
       prefix that only submits makes the file check below fail; a non-zero exit of a command
       counts as a failure. --print-commands prints the commands (with PREFIX if given) and runs
       no DUMP, for submitting them by other means (steps 1 and 2 and the fragment count still run;
       with --hf-from <workdir> step 2 only loads hf.chk).
   Threads are the caller's: set OMP_NUM_THREADS / MKL_NUM_THREADS (the shipped DUMP jobs ran
   8 threads; a DUMP worker of Trp-cage peaks at about 230 GB of memory).
4. Checks that every requested cluster_NNN.h5 exists and is a readable HDF5 file with a group,
   that every worker printed the HF reuse line and (launcher) exited 0; exits 1 otherwise.

Outputs: <out dir>/config.yaml, <workdir>/hf.chk, hf_npy/, cluster_NNN.h5 (and, with a
launcher, <out>/dump_logs/). ccsd_check.py takes the workdir; assemble.py takes <out dir>/config.yaml.
"""

import argparse
import concurrent.futures
import contextlib
import gc
import io
import os
import resource
import shlex
import shutil
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, io.UnsupportedOperation):
    pass

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_paths as rp  # noqa: E402

REUSE_LINE = "[HF] worker: reused converged RHF"


def write_config(conf, out, workdir_name, hf_gpu):
    src = os.path.join(rp.rerun_dir(conf), "config.yaml")
    with open(src) as fh:
        c = yaml.safe_load(fh)
    c["calculation"]["workdir"] = os.path.join(out, workdir_name)
    c["calculation"]["restart"] = False
    c["calculation"]["geometry_file"] = os.path.join(rp.rerun_dir(conf), rp.STRUCTURE[conf])
    c["hf"]["gpu"] = bool(hf_gpu)
    path = os.path.join(out, "config.yaml")
    with open(path, "w") as fh:
        yaml.safe_dump(c, fh, sort_keys=False)
    return path


def valid_h5(path):
    if not os.path.isfile(path):
        return False
    try:
        with h5py.File(path, "r") as h:
            return len(list(h.keys())) > 0
    except (OSError, RuntimeError):
        return False


def peak_rss_gib():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == "darwin" else r / 2 ** 20   # bytes on macOS, KiB on Linux


class Tee(io.TextIOBase):
    """Writes to the real stdout and keeps a copy, to find the worker's HF reuse line."""

    def __init__(self, stream):
        self.stream, self.buf = stream, io.StringIO()

    def write(self, s):
        self.buf.write(s)
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()

    def fileno(self):
        return self.stream.fileno()

    def isatty(self):
        return self.stream.isatty()

    @property
    def encoding(self):
        return self.stream.encoding


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("conf", choices=sorted(rp.CONFS))
    p.add_argument("out", help="output folder (config.yaml, the workdir)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf", choices=("gpu", "cpu"), help="run the HF here, on GPU (gpu4pyscf) or CPU")
    g.add_argument("--hf-from", metavar="DIR", help="reuse DIR/hf.chk and DIR/hf_npy")
    p.add_argument("--hf-only", action="store_true", help="stop after the HF")
    p.add_argument("--frags", default="", help="comma-separated fragment indices (default: all)")
    p.add_argument("--workdir-name", default="jobs_EWF")
    p.add_argument("--source", default=rp.SOURCE, help="driver folder (default: the repository's Source/)")
    p.add_argument("--launcher", default=None, help="prefix for one DUMP worker command per fragment")
    p.add_argument("--parallel", type=int, default=1, help="launcher commands run at once (default 1)")
    p.add_argument("--print-commands", action="store_true",
                   help="print the per-fragment worker commands and run none")
    p.add_argument("--python", default=sys.executable, help="python for the worker commands")
    args = p.parse_args()
    if args.parallel < 1:
        p.error("--parallel must be at least 1")

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    source = os.path.abspath(args.source)
    cfg_path = write_config(args.conf, out, args.workdir_name, args.hf == "gpu")
    drv = rp.load_driver(source)
    cfg = drv.load_config(cfg_path)
    workdir = os.path.abspath(cfg["calculation"]["workdir"])
    os.makedirs(workdir, exist_ok=True)
    print(f"[rebuild] {args.conf}: config {cfg_path}, workdir {workdir}, driver {source}")
    chk = os.path.join(workdir, "hf.chk")

    t0 = time.time()
    if args.hf_from:
        src = os.path.abspath(args.hf_from)
        if not os.path.isfile(os.path.join(src, "hf.chk")) or not os.path.isdir(os.path.join(src, "hf_npy")):
            sys.exit(f"--hf-from: no hf.chk and hf_npy/ in {src}")
        if src != workdir:
            shutil.copy2(os.path.join(src, "hf.chk"), chk)
            if os.path.exists(os.path.join(workdir, "hf_npy")):
                shutil.rmtree(os.path.join(workdir, "hf_npy"))
            shutil.copytree(os.path.join(src, "hf_npy"), os.path.join(workdir, "hf_npy"))
        # Check first that hf.chk matches this molecule: otherwise build_mol_and_mf would silently
        # run a fresh SCF (about 30 min on CPU for Trp-cage) before the check below could fail.
        calc = cfg["calculation"]
        pmol = drv.gto.Mole()
        pmol.build(atom=drv.read_geometry(calc["geometry_file"]), basis=calc["basis"], verbose=0,
                   charge=calc["charge"], spin=calc["spin"], symmetry=calc["symmetry"])
        if drv._try_load_hf(pmol, chk, attach_chkfile=False,
                            density_fit=bool((cfg.get("hf") or {}).get("density_fit", False))) is None:
            sys.exit(f"--hf-from: {chk} does not hold a converged RHF of this molecule")
        mol, mf = drv.build_mol_and_mf(cfg, write_chk=False)
        from pyscf import scf
        saved = scf.chkfile.load_scf(chk)[1]
        if not np.array_equal(np.asarray(mf.mo_coeff), np.asarray(saved["mo_coeff"])):
            sys.exit(f"--hf-from: {chk} was not reused (it does not match this molecule)")
        how = f"reused from {src}"
    else:
        mol, mf = drv.build_mol_and_mf(cfg, write_chk=True)
        if not bool(getattr(mf, "converged", False)) or not os.path.isfile(chk):
            sys.exit(f"[rebuild] the HF did not converge or wrote no {chk}")
        how = f"{args.hf.upper()} HF run here"
    print(f"[rebuild] HF energy: {mf.e_tot:.10f}  ({how}, {time.time() - t0:.0f} s, "
          f"{mol.natm} atoms, {mol.nao} AOs)")
    if args.hf_only:
        return 0

    nfrag = drv.discover_n_fragments(mf, float(cfg["ewf"]["bath_threshold"]),
                                     pinned_bath=cfg["ewf"].get("pinned_bath"))
    del mf
    gc.collect()
    print(f"[rebuild] {nfrag} fragments")
    wanted = (sorted({int(x) for x in args.frags.split(",") if x.strip()})
              if args.frags else list(range(nfrag)))
    if not wanted or wanted[0] < 0 or wanted[-1] >= nfrag:
        sys.exit(f"--frags: indices must be 0..{nfrag - 1}")

    driver_py = os.path.join(source, rp.DRIVER)
    prefix = shlex.split(args.launcher) if args.launcher else []
    cmds = {i: prefix + [args.python, driver_py, "--config", cfg_path, "--mode", "dump",
                         "--frag-idx", str(i)] for i in wanted}
    if args.print_commands:
        for i in wanted:
            print(shlex.join(cmds[i]))
        return 0

    no_reuse, failed = [], []
    if args.launcher is None:
        for i in wanted:
            t = time.time()
            tee = Tee(sys.stdout)
            with contextlib.redirect_stdout(tee):
                drv.run_dump_worker(i, cfg)
            if REUSE_LINE not in tee.buf.getvalue():
                no_reuse.append(i)
            print(f"[rebuild] fragment {i} done in {time.time() - t:.0f} s; "
                  f"peak RSS so far {peak_rss_gib():.1f} GiB")
    else:
        logs = os.path.join(out, "dump_logs")
        os.makedirs(logs, exist_ok=True)

        def run(i):
            log = os.path.join(logs, f"dump_{i:03d}.log")
            with open(log, "w") as fh:
                rc = subprocess.run(cmds[i], cwd=out, stdout=fh, stderr=subprocess.STDOUT).returncode
            return i, rc, log

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
            for i, rc, log in ex.map(run, wanted):
                if REUSE_LINE not in open(log, errors="replace").read():
                    no_reuse.append(i)
                if rc != 0:
                    failed.append(i)
                print(f"[rebuild] fragment {i}: exit {rc} -> {log}")

    missing = [i for i in wanted if not valid_h5(drv.fragment_paths(workdir, i)[0])]
    print(f"[rebuild] done in {time.time() - t0:.0f} s; cluster files missing for {missing or 'none'}; "
          f"HF not reused by {no_reuse or 'none'}; non-zero exit for {failed or 'none'}")
    return 1 if missing or no_reuse or failed else 0


if __name__ == "__main__":
    sys.exit(main())
