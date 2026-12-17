"""Reschedule paired waits from a completed GluePlan export."""
import argparse
import json
from pathlib import Path
from glueplan import Planner, import_station


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('station',type=Path,help='Registered station ZIP or directory')
    parser.add_argument('source',type=Path,help='Directory produced by solve_station.py --fleet --export')
    parser.add_argument('destination',type=Path,help='Separate empty export directory')
    parser.add_argument('--results',type=Path,required=True,help='Working directory for this run')
    parser.add_argument('--extract-to',type=Path,help='Empty directory when importing a ZIP')
    parser.add_argument('--max-trials',type=int,default=32)
    parser.add_argument('--numeric',action='store_true',help='Disable learned ranking for the comparison')
    args=parser.parse_args(argv)
    station=import_station(args.station,extract_to=args.extract_to)
    def progress(row):
        print(json.dumps(row,allow_nan=False),flush=True)
    with Planner(station,results_dir=args.results) as planner:
        data=planner.retime_fleet(args.source,destination=args.destination,max_trials=args.max_trials,
                                  neural_ranking=not args.numeric,progress=progress)
    print(json.dumps({k:data[k] for k in ('execution_metrics','retiming','export_directory')},allow_nan=False))


if __name__=='__main__':
    main()
