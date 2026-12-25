"""Deployable learned scorer adapter: no oracle or teacher ROI inputs."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from algorithm_a_data import ROOT,RUN
sys.path.insert(0,str(RUN/'python_deps'))
from src.cv_algorithms.trajectory_reranker import VisualTrajectoryReranker,numeric_features,calibrated_blend


class Adapter:
    def __init__(self,config,device='cuda'):
        self.config=config
        self.device=device
        self.kind=config.get('kind','neural')
        if self.kind=='ensemble':
            self.members=[Adapter(c,device=device) for c in config['members']]
            self.needs_local=any(m.needs_local for m in self.members)
        elif self.kind=='lightgbm':
            self.needs_local=True
            import joblib
            self.model=joblib.load(config['model_path'])
            self.model.set_params(n_jobs=1)
            self.pca=joblib.load(config['pca_path'])
        else:
            self.needs_local=bool(config['use_visual'])
            saved=torch.load(config.get('checkpoint_path',RUN/config['name']/'best.pt'),map_location=device,weights_only=False)
            self.model=VisualTrajectoryReranker(use_visual=config['use_visual'],numeric_dim=config['numeric_dim']).to(device)
            self.model.load_state_dict(saved['state_dict'])
            self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self,numeric,global_,local):
        if self.kind=='ensemble':
            return torch.stack([m.predict(numeric,global_,local) for m in self.members]).mean(0)
        if self.kind!='lightgbm':
            return self.model(numeric.to(self.device),global_.to(self.device),local.to(self.device))[:,-1].sigmoid()
        num=numeric.cpu().numpy()
        g=global_.cpu().numpy()
        if g.ndim==2:g=g[0]
        g=self.pca['global_pca'].transform(g[None])[0]
        loc=self.pca['local_pca'].transform(local.cpu().numpy())
        xx=np.concatenate([num,np.broadcast_to(g,(len(num),len(g))),loc],axis=1).astype('float32')
        return torch.from_numpy(self.model.predict(xx).astype('float32')).to(numeric.device)

    def blend(self,baseline,prediction,native_baseline,native_prediction):
        return calibrated_blend(baseline,prediction,native_baseline,native_prediction,self.config['alpha'])
