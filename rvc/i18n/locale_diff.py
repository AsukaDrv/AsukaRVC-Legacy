"""Compare every locale file against the reference locale (zh_CN).

Usage (from anywhere):
    python rvc/i18n/locale_diff.py          # report only
    python rvc/i18n/locale_diff.py --fix    # add missing keys, sorted like the reference

Missing keys are filled from en_US when available, otherwise left out so the
runtime fallback (en_US, then the key itself) applies. Keys that are not in
the reference locale are only removed with --prune.
"""

import argparse
import json
import os
from collections import OrderedDict

LOCALE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locale")
REFERENCE = "zh_CN"
ENGLISH = "en_US"


def load(name):
    with open(os.path.join(LOCALE_DIR, f"{name}.json"), "r", encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=OrderedDict)


def save(name, data):
    with open(os.path.join(LOCALE_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fix", action="store_true", help="write missing keys into each locale")
    parser.add_argument("--prune", action="store_true", help="with --fix, drop keys absent from the reference")
    args = parser.parse_args()

    reference = load(REFERENCE)
    english = load(ENGLISH)
    reference_keys = set(reference)

    for filename in sorted(os.listdir(LOCALE_DIR)):
        if not filename.endswith(".json"):
            continue
        name = os.path.splitext(filename)[0]
        if name == REFERENCE:
            continue
        data = load(name)
        missing = [k for k in reference if k not in data]
        extra = [k for k in data if k not in reference_keys]
        untranslated = [k for k, v in data.items() if k == v and k in english and english[k] != k]
        print(f"{name}: missing {len(missing)}, extra {len(extra)}, untranslated {len(untranslated)}")

        if not args.fix:
            continue
        for key in missing:
            if key in english:
                data[key] = english[key]
        if args.prune:
            for key in extra:
                del data[key]
        ordered = OrderedDict((k, data[k]) for k in reference if k in data)
        if not args.prune:
            for k, v in data.items():
                ordered.setdefault(k, v)
        save(name, ordered)
        print(f"  -> fixed {name}")


if __name__ == "__main__":
    main()
