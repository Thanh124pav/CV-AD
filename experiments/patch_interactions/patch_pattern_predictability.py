"""Exploratory train-log CV: can simple CV/response features predict pair gains?"""
from patch_interaction_bruteforce import *
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor,export_text
import pandas as pd

def main():
 df=pd.read_csv(OUT/'exact_pair_interactions.csv');df=df[np.isfinite(df.gain)].copy();n=len(df);basic=[];visual=[];responses=[]
 for _,r in df.iterrows():
  a,b=r.level_a,r.level_b;basic.append([r.feature_a,r.feature_b,a,b,a*b,a+b,abs(a-b)]);visual.append([r.edge_a,r.edge_b,np.log((r.edge_a+1e-5)/(r.edge_b+1e-5)),r.potential_a,r.potential_b,r.potential_a-r.potential_b,r.response_correlation,float(r.same_camera),r.distance_px/1148 if np.isfinite(r.distance_px) else -1])
 response=np.empty((n,12),dtype='float32')
 for token,indices in df.groupby('token',sort=False).indices.items():
  p=np.load(ROOT/'scenes'/token/'profiles.npz');v=p['profiles'];s=p['scores'];ids=p['diverse_ids'];base=s[0];scale=max(float(base[ids].std()),1e-3);lookup={tuple(x):i for i,x in enumerate(v)};prob=1/(1+np.exp(-p['logits'][:,ids,:3]));bp=prob[0].mean(0)
  for j in indices:
   r=df.iloc[j];vis=np.zeros(5);vis[int(r.feature_a)-1]=r.level_a;vis[int(r.feature_b)-1]=r.level_b;ix=lookup[tuple(vis)];d=(s[ix,ids]-base[ids])/scale;center=d-d.mean();co=prob[ix].mean(0)-bp;response[j]=np.r_[center.std(),center.max(),center.min(),d[0]-d[1],base[ids].std(),prob[0].mean(0),co,float(s[ix].argmax()!=base.argmax())]
  print('PREDICT_FEATURES',token,flush=True)
 basic=np.array(basic);visual=np.nan_to_num(np.array(visual),nan=0.);response=np.nan_to_num(response);features={'levels_only':basic,'levels_and_cv':np.c_[basic,visual],'levels_cv_and_response':np.c_[basic,visual,response]};y=df.gain.to_numpy();logs=df.log.to_numpy();splits=df.split.to_numpy();tokens=df.token.to_numpy();weights=np.ones(n)
 for log in set(logs):
  for token in set(tokens[logs==log]):
   ix=tokens==token;weights[ix]=1/(ix.sum()*len(set(tokens[logs==log])))
 train=np.flatnonzero(splits=='train');validation=np.flatnonzero(splits=='val');test=np.flatnonzero(splits=='test');results={};predictions={}
 for name,x in features.items():
  oof=np.full(n,np.nan)
  for tr,va in GroupKFold(5).split(x[train],y[train],logs[train]):
   m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=10.,learning_rate=.05,early_stopping=False,random_state=11);m.fit(x[train[tr]],y[train[tr]],sample_weight=weights[train[tr]]);oof[train[va]]=m.predict(x[train[va]])
  m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=10.,learning_rate=.05,early_stopping=False,random_state=11).fit(x[train],y[train],sample_weight=weights[train]);oof[validation]=m.predict(x[validation]);oof[test]=m.predict(x[test]);predictions[name]=oof;stats={}
  for split in ['train','val','test']:
   mask=splits==split;zero=(y[mask]**2);loss=(y[mask]-oof[mask])**2;ratio=1-float(np.average(loss,weights=weights[mask]))/max(float(np.average(zero,weights=weights[mask])),1e-20);stats[split]=dict(variance_explained_vs_zero=ratio,weighted_rmse=float(np.sqrt(np.average(loss,weights=weights[mask]))),rows=int(mask.sum()),logs=len(set(logs[mask])))
  results[name]=stats;print('PREDICT_MODEL',name,stats,flush=True)
 cols=['feature_a','feature_b','level_a','level_b','level_product','level_sum','level_difference','edge_a','edge_b','edge_log_ratio','potential_a','potential_b','potential_difference','isolated_response_correlation','same_camera','distance'];tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=100,random_state=11).fit(features['levels_and_cv'][train],y[train],sample_weight=weights[train]);(OUT/'EXPLORATORY_TREE.txt').write_text(export_text(tree,feature_names=cols,decimals=5))
 dump(OUT/'PREDICTABILITY.json',dict(scope='Exploratory diagnostics only. 5fold train-log CV; train-fit models applied to validation and already-openedtest (descriptive). Features exclude oracle and future. Regression predicts pair accuracy gain, not new deployableprimary. Weighted equally perlog and per scene within log. No hyperparameter tuning. Greater than0 explained error vs zero means improvement in gain prediction.',results=results,feature_groups=dict(levels_only=7,cv=9,current_score_and_risk_response=12),train_tree=str(OUT/'EXPLORATORY_TREE.txt')))

if __name__=='__main__':main()
