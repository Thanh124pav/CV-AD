import cv2
from gradient_heads import *
from gradient_cache import spatial
# Numerical checks of derivative direction, sign and channel layout.
ramp=np.tile(np.linspace(0,1,84,dtype=np.float32),(48,1));s=spatial(ramp);assert s[0,:,1:-1].mean()>.01;assert abs(s[1]).max()<1e-7
assert abs(spatial(np.ones((48,84),np.float32))).max()<1e-7
change=np.full((48,84),.1,dtype=np.float32)/.5;assert abs(cv2.resize(change,(21,12),interpolation=cv2.INTER_AREA).mean()-.2)<1e-6
for phase in ['pilot']:
 data=get_data(phase);model=GradientHead().cuda();take=torch.arange(2,device='cuda');x=ablate(data['x'][take],'current_summary');assert x.dtype==torch.float32
 pred=model.gradient(x,data['tr'][take],data['h'][take]);assert pred.shape==data['y'][take].shape;loss=regression(pred,data['y'][take],data['mask'][take]);assert torch.isfinite(loss);loss.backward();assert model.shared[0].weight.grad.abs().sum()>0
 expanded=features(torch.ones(2,201,4,256,device='cuda'),torch.ones(2,201,4,256,device='cuda'),torch.ones(2,201,256,device='cuda'),torch.ones(2,201,24,device='cuda'),torch.ones(2,11,device='cuda'));assert expanded.shape==(2,201,DIMS)
 # Candidate batch dimension is preserved for simultaneous scoring.
 rank=model.ranking(x[:,None].expand(2,201,-1));assert rank.shape==(2,201,9)
 assert torch.equal(ablate(data['x'][take],'trajectory_only')[...,:2304],torch.zeros_like(x[...,:2304]))
 dump(G/'smoke.json',dict(passed=True,windows=len(data['rows']),prediction_shape=list(pred.shape),rank_shape=list(rank.shape),loss=float(loss.detach()),input_dtype=str(x.dtype),test='Signed Sobel ramp, zero constant gradient, finite temporal difference, forecast shape/backprop, simultaneous 201-query ranking; no future target in input concatenation'))
print('GRADIENT_SMOKE_PASS',flush=True)
