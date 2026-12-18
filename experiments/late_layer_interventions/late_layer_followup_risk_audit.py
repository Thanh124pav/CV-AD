"""Do V edits improve quality terms or change confidence variation among valid plans?"""
from late_layer_followup_content import *

def run():
 entries=[(None,e) for e in ROWS if e['split'] in ['val','test']]
 for root in [R/n for n in ['fresh','fresh_expanded']]:entries += [(root,dict(e,split='replication')) for e in json.loads((root/'data/manifest.json').read_text())['scenes']]
 rows=[]
 for root,e in entries:
  b,keep,y,c=labels(e,root);z=np.load(C/e['split']/f"{e['token']}.npz");valid=np.prod(c[:,:4],axis=1)==1;oo=~np.isin(b['sources'][keep],['native','gtrs_native_top64']);mask=valid&oo
  for method in ['clean','value_current','value_rowshuffle','value_donor','value_noise']:
   comp=z['components_'+method][keep];risk,quality=terms(comp);p=np.exp(-np.logaddexp(0,-comp[:,:3]));i,j=np.triu_indices(len(y),1);ok=(abs(y[i]-y[j])>1e-6)&mask[i]&mask[j];dy=y[i]-y[j];dr=risk[i]-risk[j];dq=quality[i]-quality[j];wrong=((dr+dq)*dy<0)&ok;quality_right=(dq*dy>0)&ok
   r=dict(token=e['token'],log=e['log'],split=e['split'],method=method,DAC_squared_error=float(np.mean((p[:,1]-c[:,1])**2)),NOC_squared_error=float(np.mean((p[:,0]-c[:,0])**2)),valid_ooc_candidates=int(mask.sum()),valid_risk_std=float(risk[mask].std()) if mask.sum()>1 else None,valid_quality_std=float(quality[mask].std()) if mask.sum()>1 else None,valid_mean_DAC_probability=float(p[mask,1].mean()) if mask.any() else None,invalid_mean_DAC_probability=float(p[(c[:,1]==0)&oo,1].mean()) if ((c[:,1]==0)&oo).any() else None,quality_right_but_risk_flips_fraction=float((wrong&quality_right).sum()/ok.sum()) if ok.any() else None,quality_right_but_risk_flips_share_of_errors=float((wrong&quality_right).sum()/wrong.sum()) if wrong.any() else None)
   rows.append(r)
 fields=['DAC_squared_error','NOC_squared_error','valid_risk_std','valid_quality_std','valid_mean_DAC_probability','invalid_mean_DAC_probability','quality_right_but_risk_flips_fraction','quality_right_but_risk_flips_share_of_errors'];summary={}
 for split in ['val','test','replication']:
  for method in ['clean','value_current','value_rowshuffle','value_donor','value_noise']:
   take=[r for r in rows if r['split']==split and r['method']==method];summary[split+'/'+method]={field:float(np.mean([r[field] for r in take if r[field] is not None])) if any(r[field] is not None for r in take) else None for field in fields}
 dump(C/'RISK_AUDIT.json',dict(summary=summary,per_scene=rows,scope='Retrospective oracle-assisted diagnostic; masks/inference never use these targets. Candidate set201 labels, std restricted to valid common-OOC. Squared error is descriptive, not fully validated calibration benchmark.'))
 lines=['# Risk-confidence audit','Do valid trajectories become easier to rank because quality terms improve or risk confidence varies less? Retrospective targets used only here.','split/method | valid risk std | valid quality std | DAC squared error | valid mean DAC prob | invalid mean DAC prob | quality-right but risk-flips pair fraction','---|---:|---:|---:|---:|---:|---:']
 for key,v in summary.items():
  vals=[v[k] for k in ['valid_risk_std','valid_quality_std','DAC_squared_error','valid_mean_DAC_probability','invalid_mean_DAC_probability','quality_right_but_risk_flips_fraction']];lines.append(key+' | '+' | '.join('NA' if x is None else f'{x:.5f}' for x in vals))
 (C/'RISK_AUDIT.md').write_text('\n'.join(lines)+'\n');print('RISK_AUDIT_DONE',flush=True)
if __name__=='__main__':run()
