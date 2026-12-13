"""Scan the project for i18n("...") keys and compare them with the reference locale.

Usage (from anywhere):
    python rvc/i18n/scan_i18n.py                # report only
    python rvc/i18n/scan_i18n.py --write        # add missing keys to zh_CN.json
    python rvc/i18n/scan_i18n.py --write --prune  # also remove keys no longer used

Keys are added to the reference locale with their own text as the value,
so existing translations are never overwritten.
"""

import argparse
import ast
import json
import os
from collections import OrderedDict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REFERENCE_LOCALE = os.path.join(REPO_ROOT, "rvc", "i18n", "locale", "zh_CN.json")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "env", "node_modules"}


def extract_i18n_strings(tree):
    """Collect string literals passed to a call to a name called ``i18n``."""
    keys = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "i18n"
        ):
            for arg in node.args:
                # ast.Str was removed in Python 3.12; ast.Constant is the replacement.
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    keys.append(arg.value)
    return keys


def iter_python_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def scan(root=REPO_ROOT):
    found = OrderedDict()
    for path in iter_python_files(root):
        try:
            with open(path, "r", encoding="utf-8") as f:
                source = f.read()
            tree = ast.parse(source, filename=path)
        except (SyntaxError, UnicodeDecodeError) as error:
            print(f"skip {os.path.relpath(path, root)}: {error}")
            continue
        keys = extract_i18n_strings(tree)
        if keys:
            print(f"{os.path.relpath(path, root)}: {len(keys)}")
            for key in keys:
                found.setdefault(key, None)
    return list(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="add missing keys to the reference locale")
    parser.add_argument("--prune", action="store_true", help="with --write, remove unused keys")
    args = parser.parse_args()

    code_keys = scan()
    code_set = set(code_keys)
    with open(REFERENCE_LOCALE, "r", encoding="utf-8") as f:
        standard = json.load(f, object_pairs_hook=OrderedDict)

    unused = [k for k in standard if k not in code_set]
    missing = [k for k in code_keys if k not in standard]

    print()
    print("Total unique keys in code:", len(code_set))
    print("Unused keys:", len(unused))
    for key in unused:
        print("\t", key)
    print("Missing keys:", len(missing))
    for key in missing:
        print("\t", key)

    if not args.write:
        if missing or unused:
            print("\nRun with --write to update the reference locale.")
        return

    result = OrderedDict()
    if not args.prune:
        result.update(standard)
    for key in code_keys:
        result.setdefault(key, standard.get(key, key))
    if args.prune:
        result = OrderedDict((k, result[k]) for k in code_keys)
    with open(REFERENCE_LOCALE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
        f.write("\n")
    print(f"\nUpdated {os.path.relpath(REFERENCE_LOCALE, REPO_ROOT)} ({len(result)} keys).")


if __name__ == "__main__":
    main()
