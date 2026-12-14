"""Set up a work directory for the paper-reproduction scripts.

Copies the shipped configuration (reproduce/configs/) into <work>/config/, replacing the placeholders
${STELLARGX_GX_DATA} and ${STELLARGX_WORK} with the actual locations. Existing files are kept (generator scripts in
reproduce/pipeline/ write into <work>/config/ and their outputs are not overwritten) unless --force is given; files
that exist with different content are listed.

usage (from the repository root):
    export STELLARGX_WORK=/path/to/work STELLARGX_GX_DATA=/path/to/gx-campaign
    python -m reproduce.init_work [--force] [--dry-run]
"""
import argparse
import os
import sys

from reproduce import paths

TEXT_SUFFIXES = {".yaml", ".yml", ".json", ".txt", ".csv", ".env", ".cfg", ".ini", ".md", ""}


def render(data, gx_data, work):
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    return text.replace("${STELLARGX_GX_DATA}", gx_data).replace("${STELLARGX_WORK}", work).encode("utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing files in <work>/config")
    ap.add_argument("--dry-run", action="store_true", help="only report what would be written")
    args = ap.parse_args()
    work = str(paths.work())
    gx_data = str(paths.gx_data())
    dst_root = paths.work("config")
    new = same = kept = 0
    differ = []
    for root, _, files in os.walk(paths.CONFIGS):
        for name in sorted(files):
            src = os.path.join(root, name)
            rel = os.path.relpath(src, paths.CONFIGS)
            dst = dst_root / rel
            data = open(src, "rb").read()
            if os.path.splitext(name)[1] in TEXT_SUFFIXES:
                data = render(data, gx_data, work)
            if dst.exists():
                if dst.read_bytes() == data:
                    same += 1
                    continue
                if not args.force:
                    kept += 1
                    differ.append(rel)
                    continue
            if not args.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
            new += 1
    print(f"{'would write' if args.dry_run else 'wrote'} {new} files to {dst_root}; {same} already identical; "
          f"{kept} kept (differ from the shipped version)")
    for rel in differ[:50]:
        print(f"  kept: config/{rel}")
    if len(differ) > 50:
        print(f"  ... and {len(differ) - 50} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
