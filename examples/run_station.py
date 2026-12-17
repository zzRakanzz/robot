import argparse
from pathlib import Path
import glueplan
parser=argparse.ArgumentParser()
parser.add_argument('station',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--cold',action='store_true')
parser.add_argument('--resume',action='store_true')
args=parser.parse_args()
result=glueplan.train_station(args.station,args.output,passes=2,cold=args.cold,resume=args.resume)
print('joint_verified',result['joint_verified'],'scheduled',result['scheduled'],'pending',result['pending'])
