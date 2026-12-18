from common import *
import lzma,pickle,concurrent.futures,argparse
from oracle_navsim_official_raw_pdms import evaluate
METHODS=['anchor','original_toad','attenuated_raw','attenuated_calibrated']
def process(task):
 root,e=task;target=root/'risk_cem'/f"{e['token']}_oracle.npz"
 if target.exists():return
 b=np.load(root/'risk_cem'/f"{e['token']}.npz");cache=pickle.load(lzma.open(root/'metric_cache'/e['log']/'unknown'/e['token']/'metric_cache.pkl','rb'));out=evaluate(cache,np.stack([b[k] for k in METHODS]),check=True);np.savez_compressed(target,methods=np.array(METHODS),**out);print('RISK_CEM_CANONICAL_LABEL',e['token'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root);rows=json.loads((root/'data/manifest.json').read_text())['scenes']
 with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(process,[(root,e) for e in rows]))
 dump(root/'risk_cem_complete.json',dict(scenes=len(rows),methods=METHODS,purpose='Withheld fresh downstream confirmation; do not tune using these outcomes'))
