from common import *
OUT=R/'paper_visual_interactions_20261211'
from oracle_navsim_official_raw_pdms import evaluate
import lzma,pickle,concurrent.futures,hashlib

def one(e):
 path=OUT/'cem'/f"{e['token']}.npz";target=OUT/'cem'/f"{e['token']}_oracle.npz"
 if target.exists():return
 gt=np.load(OUT/'oracle/test'/f"{e['token']}.npz");cachepath=str(gt['metric_cache_path']) if 'metric_cache_path' in gt.files else str(OUT/'metric_cache'/e['log']/'unknown'/e['token']/'metric_cache.pkl');cache=pickle.load(lzma.open(cachepath,'rb'));z=np.load(path);result=evaluate(cache,z['trajectories'],check=True)
 with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,names=z['names'],**result)
 target.with_suffix('.partial').replace(target);print('PAPER_CEM_ORACLE',e['token'],flush=True)

def main():
 while not (OUT/'CEM_PREDICTIONS_DONE.json').exists() or not (OUT/'ORACLE_TEST_DONE.json').exists():time.sleep(15)
 rows=[e for e in json.loads((OUT/'data/manifest.json').read_text())['scenes'] if e['split']=='test' and e['dense5']]
 dump(OUT/'CEM_OUTCOME_OPENING.json',dict(prediction_sha256={e['token']:hashlib.sha256((OUT/'cem'/f"{e['token']}.npz").read_bytes()).hexdigest() for e in rows},utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(one,rows))
 dump(OUT/'CEM_ORACLE_DONE.json',dict(scenes=len(rows)))

if __name__=='__main__':main()
