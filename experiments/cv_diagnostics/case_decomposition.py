from common import *
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
keys=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','ego_progress','time_to_collision_within_bound','comfort'];records=[]
for e in ROWS:
 if e['split']!='test':continue
 b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");z=np.load(OLD/'metrics'/f"{e['token']}_original_components.npz");ids=np.where(np.isfinite(o['oracle']))[0];y=o['oracle'][ids];s=b['baseline'][ids];p=np.stack([expit(z[k][ids]) for k in keys],-1);risk=np.log(p[:,:3].clip(1e-8,1))*[10,13,6];cont=np.log(15*p[:,3]+14*p[:,4]+2*p[:,5]);a=int(s.argmax());best=int(y.argmax());atten=int((.1*risk.sum(-1)+cont).argmax());row=dict(token=e['token'],log=e['log'],regret=float(y.max()-y[a]),original_id=int(ids[a]),oracle_best_id=int(ids[best]),attenuated_id=int(ids[atten]),original_pdms=float(y[a]),best_pdms=float(y[best]),attenuated_pdms=float(y[atten]),original_components=o['components'][ids[a]].tolist(),best_components=o['components'][ids[best]].tolist(),original_predicted_prob=dict(zip(keys,p[a].tolist())),best_predicted_prob=dict(zip(keys,p[best].tolist())),risk_delta_original_minus_best=dict(zip(keys[:3],(risk[a]-risk[best]).tolist())),continuous_delta_original_minus_best=float(cont[a]-cont[best]));records.append(row)
records.sort(key=lambda x:-x['regret']);dump(R/'metrics/failure_case_decomposition.json',records)
for n,row in enumerate(records[:6]):
 b=np.load(OLD/'candidate_bank'/f"{row['token']}.npz");o=np.load(OLD/'metrics'/f"{row['token']}_oracle.npz");z=np.load(R/'objects'/f"{row['token']}.npz");fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].scatter(z['boxes'][:,0],z['boxes'][:,1],s=8,c='gray',alpha=.4,label='Current objects')
 for label,key in [('Original','original_id'),('Oracle best (diagnostic)','oracle_best_id'),('Risk x0.1','attenuated_id')]:
  tr=b['trajectories'][row[key]];axs[0].plot(np.r_[0,tr[:,0]],np.r_[0,tr[:,1]],'-o',markersize=3,label=label)
 axs[0].set(xlim=(-10,70),ylim=(-25,25),xlabel='Forward x (m)',ylabel='Lateral y (m)');axs[0].legend(fontsize=7);axs[0].set_aspect('equal',adjustable='box');vals=list(row['risk_delta_original_minus_best'].values())+[row['continuous_delta_original_minus_best']];axs[1].bar(['NOC risk','DAC risk','Direction risk','TTC/progress/comfort'],vals);axs[1].axhline(0,color='black',lw=.6);axs[1].tick_params(axis='x',rotation=25);axs[1].set_ylabel('Original-selected minus oracle-best score contribution');fig.suptitle(f"{row['token']} | PDMS original {row['original_pdms']*100:.1f}, best {row['best_pdms']*100:.1f}");fig.tight_layout();fig.savefig(R/'figures'/f'failure_decomposition_{n}.png',dpi=150);plt.close(fig)
print('FAILURE_CASES',len(records),flush=True)
