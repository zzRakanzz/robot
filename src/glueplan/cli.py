import argparse
import json
from . import Planner, import_station


def main():
    parser = argparse.ArgumentParser(description="Input-driven cooperative dispensing planning")
    parser.add_argument("station")
    parser.add_argument("--extract-to")
    parser.add_argument("--results-dir", default="glueplan-results")
    parser.add_argument("--action", choices=("validate", "allocate", "catalog"), default="validate")
    args = parser.parse_args()
    station = import_station(args.station, extract_to=args.extract_to)
    with Planner(station, results_dir=args.results_dir) as planner:
        value = planner.validate() if args.action == "validate" else getattr(planner, args.action)()
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

