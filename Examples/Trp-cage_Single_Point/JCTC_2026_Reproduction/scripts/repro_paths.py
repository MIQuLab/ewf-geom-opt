"""Repository paths shared by the scripts of this folder, and the driver loader.

Every path is resolved from this file's location in the repository:

* ``EXAMPLE``: ``Examples/Trp-cage_Single_Point``;
* the stored JCTC 2026 data: ``JCTC_2026/EWF-SQD_FCI_Data/<Folded|Unfolded>_Conformer``
  (``SOLVR_SQD/CLUST_NNNN``, ``SOLVR_FCI/CLUST_NNNN``, ``sum_ene.log``);
* the stored EWF-CCSD reference: ``JCTC_2026/Reference_EWF-CCSD_Data/<conf>/SOLVR``;
* the rebuild inputs: ``GPU_SBD_Tight_Davidson_July_2026/<conf>/config.yaml`` and the structure
  file there;
* the driver: ``Source/EWF-CI_Geom_Opt_HPC.py`` of the repository root.
"""

import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(EXAMPLE, "..", ".."))
SOURCE = os.path.join(ROOT, "Source")
DRIVER = "EWF-CI_Geom_Opt_HPC.py"

CONFS = {"folded": "Folded_Conformer", "unfolded": "Unfolded_Conformer"}
STRUCTURE = {"folded": "folded_structure.txt", "unfolded": "unfolded_structure.txt"}
KCAL = 627.509474  # kcal/mol per Hartree


def data_dir(conf):
    """Stored EWF-(FCI,SQD) data of one conformer."""
    return os.path.join(EXAMPLE, "JCTC_2026", "EWF-SQD_FCI_Data", CONFS[conf])


def ccsd_dir(conf):
    """Stored EWF-CCSD reference clusters (CLUST_NNNN/solver_frag_NNNN.out) of one conformer."""
    return os.path.join(EXAMPLE, "JCTC_2026", "Reference_EWF-CCSD_Data", CONFS[conf], "SOLVR")


def rerun_dir(conf):
    """GPU_SBD_Tight_Davidson_July_2026 folder of one conformer (config.yaml, structure file)."""
    return os.path.join(EXAMPLE, "GPU_SBD_Tight_Davidson_July_2026", CONFS[conf])


def stored_sqd_clusters(conf):
    """Indices of the clusters the published run solved with SQD (the SOLVR_SQD folders)."""
    d = os.path.join(data_dir(conf), "SOLVR_SQD")
    return sorted(int(m.group(1)) for m in (re.fullmatch(r"CLUST_(\d+)", x) for x in os.listdir(d)) if m)


def n_stored_clusters(conf):
    """Number of stored clusters (SOLVR_SQD plus SOLVR_FCI folders)."""
    n = 0
    for sub in ("SOLVR_SQD", "SOLVR_FCI"):
        n += sum(bool(re.fullmatch(r"CLUST_\d+", x)) for x in os.listdir(os.path.join(data_dir(conf), sub)))
    return n


def sum_ene_totals(conf):
    """(partitioned cumulant, democratic partitioning) totals of the stored sum_ene.log."""
    text = open(os.path.join(data_dir(conf), "sum_ene.log")).read()
    pc = re.search(r"^Total energy \(partitioned cumulant\) *= *(-[0-9.]*)", text, re.M)
    dp = re.search(r"^Total energy \(democratic partitioning\) *= *(-[0-9.]*)", text, re.M)
    if not pc or not dp:
        sys.exit(f"no totals in {os.path.join(data_dir(conf), 'sum_ene.log')}")
    return float(pc.group(1)), float(dp.group(1))


def load_driver(source=SOURCE):
    """The ewf-geom-opt driver module from ``source`` (default: the repository's Source/).

    Its directory goes first on sys.path, so its sibling modules (sbd_wrapper, ...) are the
    ones imported, as when the driver runs as a script.
    """
    source = os.path.abspath(source)
    path = os.path.join(source, DRIVER)
    if not os.path.isfile(path):
        sys.exit(f"no {DRIVER} in {source}")
    sys.path.insert(0, source)
    spec = importlib.util.spec_from_file_location("ewf_driver", path)
    drv = importlib.util.module_from_spec(spec)
    sys.modules["ewf_driver"] = drv
    spec.loader.exec_module(drv)
    return drv
