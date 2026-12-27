"""Check the release before loading a backbone or allocating accelerator memory."""
import argparse
from pathlib import Path

from see_attn.weights import check_release, check, TURBO_PATH, TURBO_SHA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--vdn', type=Path, help='Optionally check OpenVDN Turbo as well')
    args = parser.parse_args()
    groups = check_release(args.weights)
    print('SEE-Attn: verified the student, 25 branch shards, index and 50-layer head map')
    print('Temporal / spatial head assignments:', *(sum(len(row[j]) for row in groups.values()) for j in (0, 1)))
    if args.vdn:
        check(args.vdn/TURBO_PATH, TURBO_SHA)
        print('Verified the official OpenVDN Turbo adapter.')


if __name__ == '__main__':
    main()
