"""Standalone setup and analysis tools -- importable as ``ewf_geom_opt.utilities``.

The directory on disk is ``Utilities/``; ``pyproject.toml`` maps it to this
subpackage name the same way it maps ``Source/`` to ``ewf_geom_opt``.  Nothing
moved: every tool here is still runnable directly from a checkout, exactly as
``Utilities/README.md`` documents::

    python Utilities/hpc_settings_setup.py

Why these are packaged at all
-----------------------------
``hpc_settings_setup.py`` is step one for a new cluster, and
``calculation_setup.py`` *tells the user to run it* when it cannot find a
``*_HPC_settings.yaml``.  Before this subpackage existed, a ``pip install``
produced a dead end: the installed ``ewf-setup`` pointed at
``python Utilities/hpc_settings_setup.py``, a path the install did not contain,
and there was no way to bootstrap a settings file at all.  Three tools
therefore also have console scripts -- ``ewf-hpc-setup``, ``ewf-bulk-setup``
and ``ewf-jobs-check``.

The remaining modules are the manuscript analysis tools.  They ship because
they live in this directory, and they are importable with nothing but the core
dependencies: every module here imports only the standard library and NumPy at
module level, and the heavier plotting stack (Matplotlib, PyMOL, tectonic) is
imported inside the functions that need it.  See ``Utilities/README.md``.

Same bridge as Source/, for the same reason
-------------------------------------------
These modules import each other by bare name as well --
``fragmentation_effect_analysis`` and ``quantum_sampling_effect_analysis`` both
do ``from geom_compare import ...`` -- because they are equally meant to be
runnable as loose scripts.  So this package puts its own directory on
``sys.path`` exactly as ``Source/__init__.py`` does, and the same rule applies:
**one import style per process.**  Reaching a tool here as
``ewf_geom_opt.utilities.geom_compare`` *and* as bare ``geom_compare`` would
give two module objects that share no state.
"""

import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)
