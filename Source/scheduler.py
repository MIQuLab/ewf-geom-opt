"""Job-scheduler back ends for the EWF workflow.

The driver (DUMP and solve waves) and the SBD / SQD solvers (their per-cycle
sub-jobs) each write a bash script per job and submit it.  Almost all of such a
script is scheduler-independent: the status-file protocol, the ``cd``, the
environment preamble and the worker command.  What depends on the scheduler is
collected here:

* the resource header at the top of the script (``#SBATCH`` lines),
* the names of the scheduler's job-id and task-count environment variables,
* the submit command and how the job id is read from its output,
* which submission errors are transient and worth a retry.

``config.yaml`` chooses the back end with the top-level key ``job_scheduler``
(not ``scheduler``, which ``hpc_settings.py`` already uses for a site's Slurm
conventions).  It defaults to ``slurm``, so configs written before this key
existed behave as before.  Only the Slurm back end exists so far; it reproduces
the scripts and the ``sbatch`` call that were previously written inline at each
call site.
"""


class Slurm:
    """Slurm: ``#SBATCH`` header, ``sbatch --parsable`` submission."""

    name = "slurm"
    job_id_var = "SLURM_JOB_ID"
    ntasks_var = "SLURM_NTASKS"
    submit_program = "sbatch"
    # Substrings of sbatch stderr that mark a transient controller failure
    # (overload, timeouts), which the callers retry with backoff.
    transient_markers = (
        "socket timed out", "unable to contact slurm controller", "try again",
        "resource temporarily unavailable", "temporarily unavailable",
        "communication connection failure", "connection refused", "timed out",
    )

    @staticmethod
    def options(d):
        """Yield ``--key=value`` strings from a dict, recursing into ``extra``."""
        for k, v in (d or {}).items():
            if k == "extra" and isinstance(v, dict):
                for kk, vv in v.items():
                    yield f"--{kk.replace('_', '-')}={vv}"
            else:
                yield f"--{k.replace('_', '-')}={v}"

    def header(self, job_name, out, err, resources):
        """Return the script's first lines: shebang and ``#SBATCH`` directives
        for the job name, the scheduler-level stdout/stderr files and every
        entry of ``resources`` (a dict of sbatch options)."""
        return "\n".join(
            ["#!/bin/bash",
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --output={out}",
             f"#SBATCH --error={err}"]
            + [f"#SBATCH {opt}" for opt in self.options(resources)]
        )

    def submit_command(self, script_path):
        """argv that submits ``script_path``."""
        return [self.submit_program, "--parsable", script_path]

    def parse_job_id(self, stdout):
        """Job id from the submit command's stdout (``<id>[;<cluster>]``)."""
        return stdout.strip().split(";")[0]


BACKENDS = {Slurm.name: Slurm()}


def get(cfg):
    """Back end selected by ``cfg['job_scheduler']`` (default ``slurm``)."""
    name = str((cfg or {}).get("job_scheduler", Slurm.name)).lower()
    try:
        return BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"Unknown job_scheduler {name!r} in config.yaml; expected one of "
            f"{', '.join(sorted(BACKENDS))}.") from None
