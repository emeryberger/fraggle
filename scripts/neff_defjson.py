#!/usr/bin/env python3
"""Extract def.json (Neuron's achieved DRAM memory plan) from a compiled NEFF.

The neuronx-cc compiler bakes the final buffer placement into the NEFF. This
thin wrapper around the bundled `neuronxcc.kra.NeffInfo` API pulls out the
`def.json` whose `var` map lists every placed buffer with its size and DRAM
offset (`backing_variable_off`). Feed the output to:

    fraggle def.json --format neff-plan

Usage:
    python3 neff_defjson.py MODEL.neff [-o def.json]

Requires the neuronx-cc Python package on PATH (e.g. an activated Neuron venv):
    pip install neuronx-cc --index-url https://pip.repos.neuron.amazonaws.com
"""
import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("neff", help="path to a compiled .neff")
    ap.add_argument("-o", "--output", default="def.json", help="output path")
    args = ap.parse_args()

    try:
        from neuronxcc.kra.NeffInfo import NeffInfo
    except ImportError:
        sys.stderr.write(
            "error: neuronxcc not importable. Activate a Neuron venv "
            "(pip install neuronx-cc --index-url "
            "https://pip.repos.neuron.amazonaws.com).\n"
        )
        return 2

    ni = NeffInfo(args.neff)
    def_json = ni.getDefJson()
    with open(args.output, "w") as f:
        json.dump(def_json, f)
    var = def_json.get("var", {}) if isinstance(def_json, dict) else {}
    sys.stderr.write(
        f"wrote {args.output} ({len(var)} buffers) from {args.neff}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
