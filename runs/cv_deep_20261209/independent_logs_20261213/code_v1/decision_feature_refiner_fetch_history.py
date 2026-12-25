"""Fetch only the immediately preceding four camera frames for transfer scenes.

Uses the same pinned OpenScene sensor shards and bounded streaming extractor as
fresh_fetch.py. Current frames are already present; future frames are not read.
"""
from common import *
from fresh_fetch import fetch
from concurrent.futures import ThreadPoolExecutor
import pickle, argparse


def run(cohort):
    rows=json.loads((R/cohort/'data/manifest.json').read_text())['scenes']
    mapping=json.loads(Path('/home/thanhpv/autonomous driving/planwam-data/sensor-shards.json').read_text())
    logs={};needed=set();base=P/'data/sensor_blobs'
    for e in rows:
        if e['log'] not in logs:
            logs[e['log']]=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'))
        frame=logs[e['log']][e['index']-1]
        for cam in ('CAM_F0','CAM_B0','CAM_L0','CAM_R0'):
            name=frame['cams'][cam]['data_path']
            parts=Path(name).parts
            assert name and not Path(name).is_absolute() and '..' not in parts
            if not (base/name).exists():needed.add(name)
    byshard={}
    for name in needed:
        matches=[key for key,value in mapping.items() if name.split('/')[0] in str(value)]
        if len(matches)!=1:raise RuntimeError((name,matches))
        byshard.setdefault(matches[0],set()).add(name)
    print('TRANSFER_HISTORY_NEED',cohort,'images',len(needed),'shards',len(byshard),flush=True)
    if byshard:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(fetch,byshard.items()))
    else:results=[]
    remaining=[name for name in needed if not (base/name).exists()]
    dump(R/cohort/'transfer_history_fetch.json',dict(requested=len(needed),shards=len(byshard),
         results=results,remaining=remaining))
    if remaining:raise RuntimeError(f'Missing {len(remaining)} history images')
    print('TRANSFER_HISTORY_READY',cohort,len(needed),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cohort',choices=['fresh','fresh_expanded'])
    args=parser.parse_args();run(args.cohort)
