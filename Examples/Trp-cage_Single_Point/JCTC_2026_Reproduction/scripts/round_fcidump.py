#!/usr/bin/env python
"""Write an FCIDUMP with every integral rounded as SBD f0b85ad passed it between MPI ranks.

SBD f0b85ad (the build of the published JCTC 2026 runs, as the authors state) broadcasts the FCIDUMP as text written by
a std::ostringstream with the default precision, i.e. 6 significant digits in %g style
(include/sbd/framework/fcidump.h, serializeFCIDump), and every rank, rank 0 included, rebuilds
the integrals from that text; SBD 63c1c79 (2026-01-17) fixed it. Feeding the current SBD a file
rounded the same way reproduces those integrals. The header (up to &END) is copied unchanged;
each integral line "value i j k l" becomes "%g i j k l" of the value read as a double (Python's
%g, checked identical to glibc's %g on 9.2e5 values).

    python round_fcidump.py <fci_dump.txt> <out>

Exits non-zero on an integral line without five fields or a file without &END.
"""

import io
import sys

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, io.UnsupportedOperation):
    pass


def main():
    src, out = sys.argv[1:3]
    n = 0
    with open(src) as fh, open(out, "w") as fo:
        in_header = True
        for line in fh:
            if in_header:
                fo.write(line)
                if line.strip().upper().startswith("&END") or line.strip() == "/":
                    in_header = False
                continue
            p = line.split()
            if not p:
                continue
            if len(p) != 5:
                sys.exit(f"{src}: unexpected integral line: {line!r}")
            fo.write("%g %s %s %s %s\n" % (float(p[0]), p[1], p[2], p[3], p[4]))
            n += 1
    if in_header:
        sys.exit(f"{src}: no &END")
    print(f"{n} integrals rounded to 6 significant digits -> {out}")


if __name__ == "__main__":
    main()
