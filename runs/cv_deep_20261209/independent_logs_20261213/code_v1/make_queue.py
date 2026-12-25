from common import *
import datetime
# Independent factorial sweep fixed before any new test results are inspected.
configs=[]
def add(model,depth,width,objective,seed,epochs=160):
 name=f'dec_{model}_d{depth}_w{width}_{objective}_s{seed}_e{epochs}'
 c=dict(name=name,model=model,depth=depth,width=width,objective=objective,seed=seed,epochs=epochs,patience=40)
 if c not in configs:configs.append(c)
for model in ['drivor','gtrs']:
 for objective in ['pair','hardtop','listwise']:
  for depth in ([4,1,2,3] if model=='drivor' else [3,1,2]):add(model,depth,128,objective,2)
dump(R/'configs/heads_priority.json',configs)
configs=[]
for seed in [3,5,2]:
 for model in ['drivor','gtrs']:
  for width in [0,512,128]:
   for objective in ['pair','hardtop','listwise']:
    for depth in ([4,1,2,3] if model=='drivor' else [3,1,2]):add(model,depth,width,objective,seed)
dump(R/'configs/heads_capacity.json',configs)
configs=[]
for model in ['drivor','gtrs']:
 for width in [128,512]:
  for objective in ['pair','hardtop']:
   for depth in ([4,1,2,3] if model=='drivor' else [3,1,2]):add(model,depth,width,objective,2,480)
dump(R/'configs/heads_convergence.json',configs)
print('Fixed sweep written',datetime.datetime.now(datetime.timezone.utc).isoformat())
