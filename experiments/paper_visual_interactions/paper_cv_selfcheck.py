from paper_cv_worker import profiles,full_grid,disjoint_pick
from paper_cv_analysis import anova,paired
from paper_cv_features import input_features
import itertools,numpy as np,json
from pathlib import Path
P=Path('/mnt/data/thanhpv/CV-AD');OUT=P/'runs/cv_deep_20261209/paper_visual_interactions_20261211'

def main():
 ps=profiles();assert ps.shape==(355,5);assert len(np.unique(ps,axis=0))==355;assert np.any((ps==0).all(1));allternary=set(itertools.product([-1.,0.,1.],repeat=5));assert allternary.issubset(set(map(tuple,ps)))
 oa=np.array([[(a+t*b+t*t*c)%5 for t in range(5)] for a,b,c in itertools.product(range(5),repeat=3)])
 for cols in itertools.combinations(range(5),3):assert len(np.unique(oa[:,cols],axis=0))==125
 for side,count in [(56,1008),(28,3936),(14,15744)]:
  grid=full_grid(side);assert len(grid)==count;cover=np.zeros((4,672,1148),np.uint8)
  for r in grid:cover[r['camera'],r['y']:r['y']+side,r['x']:r['x']+side]=1
  assert cover.all()
 x=np.arange(-2,3,dtype=float);axes=np.meshgrid(x,x,x,x,x,indexing='ij');first=axes[0];second=axes[1]*axes[2];f=np.stack([first,second,first+second,np.ones_like(first)],-1);fractions,total=anova(f);assert np.isclose(fractions[0,0],1);assert np.isclose(fractions[1,1],1);assert np.isclose(fractions[0,2],2/(2+4));assert np.isclose(fractions[1,2],4/(2+4))
 m=json.loads((OUT/'data/manifest.json').read_text());assert len(m['logs'])==100 and len(m['scenes'])==300;assert not set(m['logs']).intersection(m['excluded_prior_logs']);assert {s:sum(v==s for v in m['logs'].values()) for s in ['train','val','test']}==dict(train=30,val=20,test=50)
 completed=list((OUT/'scenes').glob('*/DONE.json'));feature_checks=0
 for done in completed[:2]:
  z=np.load(done.parent/'profiles.npz');features=input_features(z);assert features.shape[0]==355 and np.isfinite(features).all();assert np.array_equal(z['profiles'][0],np.zeros(5));assert np.allclose(z['scores'][0],z['baseline'],atol=0,rtol=0);feature_checks+=1
 result=dict(passed=True,checks=['355 unique profiles and ternary inclusion','125row strength3 orthogonal array','complete pixel coverage56/28/14','ANOVA exact additive/pairwise recovery','100new logs with disjoint30/20/50roles','inference feature shape/finite/identity'],completed_feature_cases=feature_checks);(OUT/'IMPLEMENTATION_SELFCHECK.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
