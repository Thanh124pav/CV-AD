"""Causal, track-aware patch refiner with intervention-trained decision potential.

Only current/past visual fields are read from diagnostic caches. In particular,
GT overlap, track identities, moving-object ROI and future oracle metrics are
never model inputs. Oracle is read only by the optional evaluation stage.
"""
from common import *
from build_bank import load_model, image_input
from decision_feature_refiner import score, rgb_and_blur, scene_inputs, clean_with_representation
from torch import nn
import torch.nn.functional as F
import argparse, hashlib

OUT = R / 'decision_feature_refiner_v3_flowfixed_20261211'
GRID = (12, 21)
MEAN = torch.tensor([.485, .456, .406], device='cuda')[None, None, :, None, None]
STD = torch.tensor([.229, .224, .225], device='cuda')[None, None, :, None, None]


def _unit(x):
    return F.normalize(x.float(), dim=1, eps=1e-6)


def causal_features(token):
    """Dense visual matching plus KLT reliability, without diagnostic GT fields."""
    dense = R / 'intensity_gradient/dense'
    with np.load(dense / f'{token}_cues.npz') as z:
        flow = torch.from_numpy(z['flow'].copy()).cuda().float()
        intensity = torch.from_numpy(z['photometric_It'].copy()).cuda().float()
        previous = str(z['previous_token'])
        ready = bool(z['previous_ready'])
    with np.load(R / 'temporal/cache' / f'{token}.npz') as z:
        residual = torch.from_numpy(z['flow'][..., 2:4].copy()).cuda().float().permute(0, 3, 1, 2)
        affine_valid = torch.from_numpy(z['flow_stats'][:, 4].copy()).cuda().float()[:, None, None, None]
        dt = float((z['timestamps'][-1]-z['timestamps'][-2])/1e6)
    assert 0 < dt < 2, (token, dt)
    with np.load(dense / f'{token}.npz') as z:
        current3 = torch.from_numpy(z['patch3'].copy()).cuda().permute(0, 3, 1, 2).float()
        current12 = torch.from_numpy(z['patch12'].copy()).cuda().permute(0, 3, 1, 2).float()
    if ready:
        with np.load(dense / f'{previous}.npz') as z:
            past3 = torch.from_numpy(z['patch3'].copy()).cuda().permute(0, 3, 1, 2).float()
            past12 = torch.from_numpy(z['patch12'].copy()).cuda().permute(0, 3, 1, 2).float()
        yy, xx = torch.meshgrid(torch.arange(12, device='cuda'),
                                torch.arange(21, device='cuda'), indexing='ij')
        # Cue flow is pixels/SECOND at 84x48; multiply by frame dt, then /4 to 21x12.
        lookup = torch.stack(((xx[None] + flow[..., 0] * dt / 4) / 20 * 2 - 1,
                              (yy[None] + flow[..., 1] * dt / 4) / 11 * 2 - 1), -1)
        match3 = (1 + (_unit(current3) * _unit(F.grid_sample(past3, lookup,
                        align_corners=True))).sum(1, keepdim=True)) / 2
        match12 = (1 + (_unit(current12) * _unit(F.grid_sample(past12, lookup,
                        align_corners=True))).sum(1, keepdim=True)) / 2
    else:
        match3 = torch.zeros((4, 1, *GRID), device='cuda')
        match12 = torch.zeros_like(match3)
    # The motion-compensated residual is aligned to current pixels.
    with np.load(R / 'detections' / f'{token}.npz') as z:
        detections = z['detections'].copy()  # camera, xyxy, class, confidence only
    track = np.zeros((4, 1, *GRID), np.float32)
    detected = np.zeros_like(track)
    for j, det in enumerate(detections):
        cam = int(det[0]); x0, y0, x1, y1 = det[1:5]
        a = max(0, int(x0 / 1148 * 21)); b = min(21, int(np.ceil(x1 / 1148 * 21)))
        c = max(0, int(y0 / 672 * 12)); d = min(12, int(np.ceil(y1 / 672 * 12)))
        if a < b and c < d:
            detected[cam, 0, c:d, a:b] = np.maximum(detected[cam, 0, c:d, a:b], det[6])
    records = json.loads((R / 'klt_tracking' / f'{token}.json').read_text())['records']
    for rec in records:
        if rec['step'] != 1 or not rec['valid']:
            continue
        cam = int(rec['camera']); j = int(rec['detection_index'])
        if j >= len(detections):
            continue
        _, x0, y0, x1, y1, _, confidence = detections[j]
        a = max(0, int(x0 / 1148 * 21)); b = min(21, int(np.ceil(x1 / 1148 * 21)))
        c = max(0, int(y0 / 672 * 12)); d = min(12, int(np.ceil(y1 / 672 * 12)))
        reliability = float(confidence) * min(1., rec['inliers'] / 16) * \
                      float(rec['retained_fraction']) * np.exp(-float(rec['fb_median_px']) / 3)
        if a < b and c < d:
            track[cam, 0, c:d, a:b] = np.maximum(track[cam, 0, c:d, a:b], reliability)
    # Convolutional edge strength at the ViT patch scale is causal and texture-aware.
    raw = torch.cat([residual.clamp(-2, 2), intensity[:, None].clamp(-2, 2),
                     match3, match12, (match12 - match3).abs(),
                     torch.from_numpy(detected).cuda(), torch.from_numpy(track).cuda(),
                     affine_valid.expand(4, 1, *GRID)], 1)
    assert raw.shape == (4, 9, 12, 21) and torch.isfinite(raw).all()
    return raw, current3, current12, detections


def visual_features(rgb, raw, current3, current12):
    pixels = F.interpolate(rgb[0], GRID, mode='area')
    gray = .299 * rgb[0, :, 0:1] + .587 * rgb[0, :, 1:2] + .114 * rgb[0, :, 2:3]
    gx = gray[..., :, 2:] - gray[..., :, :-2]
    gy = gray[..., 2:, :] - gray[..., :-2, :]
    gx = F.pad(gx.abs(), (1, 1)); gy = F.pad(gy.abs(), (0, 0, 1, 1))
    gradient = F.adaptive_avg_pool2d((gx + gy).clamp(0, 1), GRID)
    # Compact mid/late descriptors are learned, while matches stay explicit.
    return torch.cat([pixels, gradient, raw, _unit(current3), _unit(current12)], 1)


def mask_edit(rgb, blurred, mask, strength=.6):
    # Soft spatial boundaries; one active patch/object does not create a hard edge.
    gate = F.interpolate(mask[:, None], rgb.shape[-2:], mode='bilinear', align_corners=False)[None]
    return ((rgb + strength * gate * (rgb - blurred)).clamp(0, 1) - MEAN) / STD


class TrackGraphRefiner(nn.Module):
    """Small mid/late fusion with edge-conditioned local interaction."""
    def __init__(self):
        super().__init__()
        self.early = nn.Conv2d(384, 12, 1, bias=False)
        self.late = nn.Conv2d(384, 12, 1, bias=False)
        self.stem = nn.Sequential(nn.Conv2d(37, 32, 1), nn.GELU(),
                                  nn.Conv2d(32, 32, 3, padding=1, groups=4), nn.GELU())
        self.query = nn.Conv2d(32, 8, 1)
        self.key = nn.Conv2d(32, 8, 1)
        self.value = nn.Conv2d(32, 16, 1)
        self.head = nn.Sequential(nn.Conv2d(48, 16, 1), nn.GELU(), nn.Conv2d(16, 1, 1))
        self.interaction_head = nn.Sequential(nn.Linear(66, 16), nn.GELU(), nn.Linear(16, 1))

    def encode(self, features):
        x = torch.cat([features[:, :13], self.early(features[:, 13:397]),
                       self.late(features[:, 397:781])], 1)
        h = self.stem(x)
        q = self.query(h).flatten(2)[:, :, None, :]
        k = F.unfold(self.key(h), 3, padding=1).reshape(len(h), 8, 9, -1)
        v = F.unfold(self.value(h), 3, padding=1).reshape(len(h), 16, 9, -1)
        attention = ((q * k).sum(1) / 8**.5).softmax(1)
        neighborhood = (v * attention[:, None]).sum(2).reshape(len(h), 16, *GRID)
        return h, self.head(torch.cat([h, neighborhood], 1))[:, 0]

    def forward(self, features):
        if features.ndim == 5:
            batch, cams = features.shape[:2]
            return self.forward(features.flatten(0, 1)).reshape(batch, cams, *GRID)
        return self.encode(features)[1]

    def predict_interaction(self, h, masks, pair):
        a, b = masks[pair[0]], masks[pair[1]]
        embeddings = []
        for mask in [a, b]:
            embeddings.append((h * mask[:, None]).sum((0, 2, 3)) /
                              mask.sum().clamp_min(1))
        overlap = (a * b).sum() / (a + b).clamp_max(1).sum().clamp_min(1)
        same_camera = (a.sum((1, 2)) * b.sum((1, 2))).sum() / (a.sum()*b.sum()).clamp_min(1)
        return self.interaction_head(torch.cat([*embeddings, overlap[None], same_camera[None]]))[0]


class DirectionHead(nn.Module):
    """Two small utility maps: sharpening and blurring, trained with train oracle only."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(45,16,1),nn.GELU(),
                               nn.Conv2d(16,16,3,padding=1,groups=4),nn.GELU(),
                               nn.Conv2d(16,2,1))

    def forward(self,base,features):
        with torch.no_grad(): h,_=base.encode(features)
        return self.net(torch.cat([h,features[:,:13]],1))


def proposals(raw, detections):
    """Detector objects plus local motion/gradient events, all pre-score."""
    masks = []
    ranked = sorted(detections, key=lambda d: float(d[6]) * np.sqrt(max(0, d[3]-d[1]) * max(0, d[4]-d[2])), reverse=True)
    for d in ranked:
        cam = int(d[0]); x0, y0, x1, y1 = d[1:5]
        a = max(0, int(x0 / 1148 * 21)); b = min(21, int(np.ceil(x1 / 1148 * 21)))
        c = max(0, int(y0 / 672 * 12)); f = min(12, int(np.ceil(y1 / 672 * 12)))
        if b <= a or f <= c or (b-a)*(f-c) > 60:
            continue
        m = torch.zeros((4, *GRID), device='cuda'); m[cam, c:f, a:b] = 1
        if not any((m * old).sum() / m.sum() > .6 for old in masks):
            masks.append(m)
        if len(masks) == 4: break
    # residual flow, photometric derivative, and unstable feature matches.
    cue = raw[:, 0:2].square().sum(1).sqrt() + .3 * raw[:, 2].abs() + \
          .3 * (1 - raw[:, 4]) + .2 * raw[:, 6]
    cue = F.avg_pool2d(cue[:, None], 3, stride=1, padding=1)[:, 0]
    for flat in cue.flatten().argsort(descending=True).tolist():
        cam, y, x = np.unravel_index(flat, (4, *GRID))
        m = torch.zeros((4, *GRID), device='cuda'); m[cam, max(0,y-1):min(12,y+2), max(0,x-1):min(21,x+2)] = 1
        if any((m * old).sum() / m.sum() > .3 for old in masks): continue
        masks.append(m)
        if len(masks) == 8: break
    return torch.stack(masks)


def probe(rows):
    (OUT / 'probes').mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_model().eval().requires_grad_(False)
    for i, e in enumerate(rows):
        path = OUT / 'probes' / f"{e['token']}.npz"
        if path.exists(): continue
        bank, image, trajectories, ego = scene_inputs(e)
        rgb, blurred = rgb_and_blur(image)
        with torch.inference_mode():
            clean, _ = clean_with_representation(model, image, trajectories, ego)
            assert (clean - torch.from_numpy(bank['baseline']).cuda()).abs().max() < 2e-4
            raw, early, late, det = causal_features(e['token'])
            features = visual_features(rgb, raw, early, late)
            masks = proposals(raw, det)
            top = clean.topk(8).indices
            base_margin = clean[top] - clean[top[0]]
            effect = []
            scores = []
            for mask in masks:
                sharp = score(model, mask_edit(rgb, blurred, mask), trajectories, ego)
                blur = score(model, mask_edit(rgb, blurred, mask, -.75), trajectories, ego)
                impact = .5 * ((sharp[top]-sharp[top[0]]-base_margin).abs().mean() +
                               (blur[top]-blur[top[0]]-base_margin).abs().mean())
                effect.append(impact / clean[top].std().clamp_min(1e-5))
                scores.append(sharp)
            pair = torch.topk(torch.stack(effect), 2).indices
            both = score(model, mask_edit(rgb, blurred, masks[pair].sum(0).clamp_max(1)), trajectories, ego)
            interaction = (both - scores[int(pair[0])] - scores[int(pair[1])] + clean)[top].abs().mean()
            interaction /= clean[top].std().clamp_min(1e-5)
        temp = path.with_suffix('.partial')
        with temp.open('wb') as f:
            np.savez_compressed(f, features=features.cpu().half().numpy(),
                                masks=masks.cpu().numpy().astype('uint8'),
                                impact=torch.stack(effect).cpu().numpy(),
                                pair=pair.cpu().numpy(), interaction=np.array(float(interaction)),
                                clean=clean.cpu().numpy())
        temp.replace(path)
        print('TRACK_GRAPH_PROBE', i+1, len(rows), e['split'], e['token'], flush=True)


def load_split(split):
    rows = [e for e in ROWS if e['split']==split and (OUT/'probes'/f"{e['token']}.npz").exists()]
    data = []
    for e in rows:
        with np.load(OUT/'probes'/f"{e['token']}.npz") as z:
            data.append((torch.from_numpy(z['features'].astype('float32')).cuda(),
                         torch.from_numpy(z['masks'].astype('float32')).cuda(),
                         torch.from_numpy(z['impact'].copy()).cuda(),
                         torch.from_numpy(z['pair'].copy()).cuda(),
                         float(z['interaction'])))
    if not data: raise RuntimeError(f'No {split} probes')
    return rows, data


def augment_utility():
    """Persist measured blur/sharp trajectory responses; no labels enter inference."""
    (OUT/'utility').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model=load_model().eval().requires_grad_(False)
    rows=[e for e in ROWS if e['split'] in ('train','val')]
    for i,e in enumerate(rows):
        path=OUT/'utility'/f"{e['token']}.npz"
        if path.exists():continue
        with np.load(OUT/'probes'/f"{e['token']}.npz") as z:
            masks=torch.from_numpy(z['masks'].astype('float32')).cuda()
        bank,image,tr,ego=scene_inputs(e);rgb,blurred=rgb_and_blur(image)
        with torch.inference_mode():
            sharp=[];blur=[]
            for mask in masks:
                sharp.append(score(model,mask_edit(rgb,blurred,mask),tr,ego).cpu().numpy())
                blur.append(score(model,mask_edit(rgb,blurred,mask,-.75),tr,ego).cpu().numpy())
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,sharp=np.stack(sharp),blur=np.stack(blur))
        tmp.replace(path)
        print('TRACK_GRAPH_UTILITY_PROBE',i+1,len(rows),e['split'],e['token'],flush=True)


def utility_data(split):
    rows,data=load_split(split)
    result=[]
    for e,item in zip(rows,data):
        bank=np.load(OLD/'candidate_bank'/f"{e['token']}.npz")
        oracle=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")
        keep=np.isfinite(oracle['oracle']);y=oracle['oracle'][keep];sources=bank['sources'][keep]
        valid=np.prod(oracle['components'][keep,:4],axis=1)==1
        quality=valid&~np.isin(sources,['native','gtrs_native_top64'])
        native=np.isin(sources,['native','gtrs_native_top64'])
        def objective_scores(s):
            return .7*pair_accuracy(s[quality],y[quality])+.3*pair_accuracy(s[native],y[native])
        clean=objective_scores(bank['baseline'][keep])
        with np.load(OUT/'utility'/f"{e['token']}.npz") as z:
            utility=np.stack([[objective_scores(s[keep])-clean for s in z[kind]]
                              for kind in ['sharp','blur']])
        result.append((item[0],item[1],torch.tensor(np.nan_to_num(utility*20),device='cuda',dtype=torch.float32)))
    return rows,result


def utility_loss(head,base,item):
    features,masks,target=item
    maps=head(base,features)
    region=(maps.permute(1,0,2,3)[:,None]*masks[None]).flatten(2).sum(2)/masks.flatten(1).sum(1).clamp_min(1)[None]
    return F.smooth_l1_loss(region,target.clamp(-2,2))


def train_utility(steps):
    torch.manual_seed(79);torch.set_num_threads(4)
    base=TrackGraphRefiner().cuda().eval()
    base.load_state_dict(torch.load(OUT/'refiner.pt',map_location='cuda',weights_only=True)['state'])
    base.requires_grad_(False)
    train_rows,training=utility_data('train');val_rows,validation=utility_data('val')
    head=DirectionHead().cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.02)
    best=float('inf');history=[]
    for step in range(steps):
        head.train();ids=torch.randperm(len(training))[:min(8,len(training))].tolist()
        loss=torch.stack([utility_loss(head,base,training[j]) for j in ids]).mean()
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1);optimizer.step()
        if step%20==0 or step==steps-1:
            head.eval()
            with torch.no_grad():v=float(torch.stack([utility_loss(head,base,d) for d in validation]).mean())
            history.append(dict(step=step,train=float(loss.detach()),val=v))
            if v<best:
                best=v;torch.save(dict(state=head.state_dict(),step=step),OUT/'direction_head.pt')
            print('TRACK_GRAPH_UTILITY_TRAIN',step,v,flush=True)
    dump(OUT/'utility_training.json',dict(parameters=sum(p.numel() for p in head.parameters()),
         train_scenes=len(training),val_scenes=len(validation),selected_val_loss=best,history=history,
         target='Train-only oracle ranking utility of actual blur/sharpen intervention, never input to inference'))


def evaluate_utility(split):
    torch.set_num_threads(4)
    base=TrackGraphRefiner().cuda().eval()
    base.load_state_dict(torch.load(OUT/'refiner.pt',map_location='cuda',weights_only=True)['state'])
    head=DirectionHead().cuda().eval()
    head.load_state_dict(torch.load(OUT/'direction_head.pt',map_location='cuda',weights_only=True)['state'])
    model=load_model().eval().requires_grad_(False)
    rows=[e for e in ROWS if e['split']==split]
    strengths=[.15,.3] if split=='val' else [float(json.loads((OUT/'utility_policy.json').read_text())['strength'])]
    records=[]
    for i,e in enumerate(rows):
        bank,image,tr,ego=scene_inputs(e);rgb,blurred=rgb_and_blur(image)
        with torch.inference_mode():
            raw,early,late,_=causal_features(e['token'])
            features=visual_features(rgb,raw,early,late)
            prediction=head(base,features)
            value,decision=prediction.max(1)
            flat=value.flatten(1);k=max(1,round(flat.shape[1]*.25))
            selected=torch.zeros_like(flat).scatter_(1,flat.topk(k,dim=1).indices,1).reshape(4,*GRID)
            selected=selected*(value>0)
            direction=torch.where(decision==0,1.,-1.)
            scores={'clean':bank['baseline']}
            for strength in strengths:
                gate=selected*direction*strength
                scores[f'utility_{strength:.2f}']=score(model,mask_edit(rgb,blurred,gate,1),tr,ego).cpu().numpy()
                # Same edit values and count, but randomized spatial assignment.
                seed=int.from_bytes(hashlib.sha256(e['token'].encode()).digest()[:8],'little')
                generator=torch.Generator(device='cuda').manual_seed(seed)
                flat=gate.flatten(1)
                perm=torch.stack([torch.randperm(flat.shape[1],device='cuda',generator=generator)
                                  for _ in range(4)])
                shuffled=flat.gather(1,perm).reshape(4,*GRID)
                scores[f'shuffled_{strength:.2f}']=score(model,mask_edit(rgb,blurred,shuffled,1),tr,ego).cpu().numpy()
        oracle=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")
        keep=np.isfinite(oracle['oracle']);y=oracle['oracle'][keep];sources=bank['sources'][keep]
        ooc=~np.isin(sources,['native','gtrs_native_top64']);valid=np.prod(oracle['components'][keep,:4],axis=1)==1
        for name,s in scores.items():
            s=s[keep];chosen=int(s.argmax())
            records.append(dict(token=e['token'],log=e['log'],method=name,
                quality=pair_accuracy(s[ooc&valid],y[ooc&valid]),native=pair_accuracy(s[~ooc],y[~ooc]),
                regret=float(y.max()-y[chosen]),zero=float(not valid[chosen])))
        print('TRACK_GRAPH_UTILITY_EVAL',i+1,len(rows),split,e['token'],flush=True)
    methods=['clean']+[f'{name}_{x:.2f}' for x in strengths for name in ['utility','shuffled']]
    summary={name:{key:float(np.nanmean([r[key] for r in records if r['method']==name]))
                   for key in ['quality','native','regret','zero']} for name in methods}
    if split=='val':
        base_score=summary['clean']
        eligible=[name for name in methods if (name=='clean' or name.startswith('utility_')) and
                  summary[name]['quality']>=base_score['quality'] and
                  summary[name]['native']>=base_score['native'] and summary[name]['regret']<=base_score['regret']]
        selected=max(eligible,key=lambda name:summary[name]['quality']+.5*summary[name]['native'])
        strength=0 if selected=='clean' else float(selected.split('_')[1])
        dump(OUT/'utility_policy.json',dict(selected=selected,strength=strength,summary=summary,
            selection='Validation-only non-degradation constraints; no-op permitted.'))
    dump(OUT/f'utility_{split}_results.json',dict(summary=summary,per_scene=records,
         scope='Train-only utility labels; frozen trajectory bank; old development splits'))
    print(json.dumps(summary,indent=2),flush=True)


def objective(net, item):
    features, masks, impact, pair, interaction = item
    h, pred = net.encode(features)
    # Region-average potential; criticality is a score-margin finite difference.
    region = (pred[None] * masks).flatten(1).sum(1) / masks.flatten(1).sum(1).clamp_min(1)
    target = impact.clamp(0, 5).log1p()
    loss = F.smooth_l1_loss(region, target)
    loss += .2 * F.mse_loss(F.softmax(region, 0), F.softmax(2*target, 0))
    interaction_pred = net.predict_interaction(h, masks, pair)
    loss += .1 * F.smooth_l1_loss(interaction_pred, torch.tensor(np.log1p(min(interaction, 5)), device='cuda'))
    return loss


def train(steps):
    torch.manual_seed(73); torch.set_num_threads(4)
    train_rows, training = load_split('train'); val_rows, validation = load_split('val')
    net = TrackGraphRefiner().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.02)
    best = float('inf'); history=[]
    OUT.mkdir(parents=True, exist_ok=True)
    for step in range(steps):
        net.train(); batch = torch.randperm(len(training))[:min(4,len(training))].tolist()
        loss = torch.stack([objective(net, training[j]) for j in batch]).mean()
        optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); optimizer.step()
        if step % 20 == 0 or step == steps-1:
            net.eval()
            with torch.no_grad(): val = float(torch.stack([objective(net, d) for d in validation]).mean())
            history.append(dict(step=step, train=float(loss.detach()), val=val))
            if val < best:
                best=val; torch.save(dict(state=net.state_dict(), step=step,
                                          train_tokens=[r['token'] for r in train_rows],
                                          val_tokens=[r['token'] for r in val_rows]), OUT/'refiner.pt')
            print('TRACK_GRAPH_TRAIN', step, val, flush=True)
    dump(OUT/'training.json',dict(parameters=sum(p.numel() for p in net.parameters()),
         train_scenes=len(training), val_scenes=len(validation), selected_val_loss=best, history=history,
         inputs='current RGB/gradient, camera-compensated flow, temporal intensity, warped layer3/12 feature matching, detector confidence, KLT reliability',
         supervision='train-only blur/sharpen top-8 trajectory score-margin finite differences'))


def evaluate(rows):
    torch.set_num_threads(4)
    net=TrackGraphRefiner().cuda().eval()
    checkpoint=torch.load(OUT/'refiner.pt', map_location='cuda',weights_only=True)
    net.load_state_dict(checkpoint['state'])
    sha=hashlib.sha256((OUT/'refiner.pt').read_bytes()).hexdigest()
    model=load_model().eval().requires_grad_(False)
    (OUT/'evaluation').mkdir(exist_ok=True)
    records=[]
    for i,e in enumerate(rows):
        path=OUT/'evaluation'/f"{e['token']}.npz"
        reusable=False
        if path.exists():
            with np.load(path) as z: reusable='checkpoint_sha256' in z and str(z['checkpoint_sha256'])==sha
        if reusable:
            with np.load(path) as z: variants={key:z[key] for key in ['clean','learned','heuristic','random','uniform',
                                                                     'no_matching','no_tracking','no_gradient']}
        else:
            bank,image,tr,ego=scene_inputs(e);rgb,blurred=rgb_and_blur(image)
            with torch.inference_mode():
                clean,_=clean_with_representation(model,image,tr,ego)
                raw,early,late,_=causal_features(e['token'])
                features=visual_features(rgb,raw,early,late)
                potential=net(features)
                cue=(raw[:,0:2].square().sum(1).sqrt()+raw[:,2].abs()+raw[:,7])
                random=torch.rand(potential.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(17+i))
                variants={'clean':clean.cpu().numpy()}
                masks={}
                for name,rank in [('learned',potential),('heuristic',cue),('random',random),('uniform',torch.ones_like(potential))]:
                    if name=='uniform': mask=torch.ones_like(rank)
                    else:
                        flat=rank.flatten(1); k=max(1,round(flat.shape[1]*.25))
                        mask=torch.zeros_like(flat).scatter_(1,flat.topk(k,dim=1).indices,1).reshape(4,*GRID)
                    masks[name]=mask.cpu().numpy().astype('uint8')
                    variants[name]=score(model,mask_edit(rgb,blurred,mask),tr,ego).cpu().numpy()
                # Paired input ablations retain identical intervention budget.
                for name, indices in [('no_matching',[7,8,9]),('no_tracking',[11]),
                                      ('no_gradient',[3,6])]:
                    reduced=features.clone();reduced[:,indices]=0
                    rank=net(reduced).flatten(1)
                    k=max(1,round(rank.shape[1]*.25))
                    mask=torch.zeros_like(rank).scatter_(1,rank.topk(k,dim=1).indices,1).reshape(4,*GRID)
                    masks[name]=mask.cpu().numpy().astype('uint8')
                    variants[name]=score(model,mask_edit(rgb,blurred,mask),tr,ego).cpu().numpy()
            assert np.max(abs(variants['clean']-bank['baseline']))<2e-4
            tmp=path.with_suffix('.partial')
            with tmp.open('wb') as f: np.savez_compressed(f,**variants,**{f'mask_{k}':v for k,v in masks.items()},
                                                     checkpoint_sha256=np.array(sha))
            tmp.replace(path)
        bank=np.load(OLD/'candidate_bank'/f"{e['token']}.npz")
        oracle=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")
        keep=np.isfinite(oracle['oracle']); y=oracle['oracle'][keep]; source=bank['sources'][keep]
        ooc=~np.isin(source,['native','gtrs_native_top64']); valid=np.prod(oracle['components'][keep,:4],axis=1)==1
        for name,s in variants.items():
            s=s[keep]; chosen=int(s.argmax())
            records.append(dict(token=e['token'],split=e['split'],method=name,
                quality=pair_accuracy(s[ooc&valid],y[ooc&valid]),
                native=pair_accuracy(s[~ooc],y[~ooc]),regret=float(y.max()-y[chosen]),
                zero=float(not valid[chosen])))
        print('TRACK_GRAPH_EVAL',i+1,len(rows),e['split'],e['token'],flush=True)
    summary={}
    for split in sorted({x['split'] for x in records}):
        for method in ['clean','learned','heuristic','random','uniform',
                       'no_matching','no_tracking','no_gradient']:
            take=[x for x in records if x['split']==split and x['method']==method]
            if take: summary[f'{split}/{method}']={key:float(np.nanmean([x[key] for x in take]))
                for key in ['quality','native','regret','zero']}
    dump(OUT/'results.json',dict(summary=summary,per_scene=records,
        scope='Frozen 577-trajectory bank, old development splits; no deployment/generalization claim.'))
    print(json.dumps(summary,indent=2),flush=True)


def tune_direction():
    """Select edit direction/strength on validation only; allow the no-op."""
    torch.set_num_threads(4)
    model=load_model().eval().requires_grad_(False)
    rows=[e for e in ROWS if e['split']=='val']
    variants=['clean','sharp_top_015','sharp_top_030','blur_top_015',
              'blur_bottom_015','blur_bottom_030','sharp_bottom_015',
              'contrast_015','contrast_030']
    records=[]
    for i,e in enumerate(rows):
        bank,image,tr,ego=scene_inputs(e);rgb,blurred=rgb_and_blur(image)
        with np.load(OUT/'evaluation'/f"{e['token']}.npz") as z:
            mask=torch.from_numpy(z['mask_learned'].astype('float32')).cuda()
        # Pixel-space signed unsharp mask: positive sharpens, negative blurs.
        directions={'clean':torch.zeros_like(mask),
                    'sharp_top_015':mask*.15,'sharp_top_030':mask*.30,
                    'blur_top_015':mask*(-.15),
                    'blur_bottom_015':(1-mask)*(-.15),
                    'blur_bottom_030':(1-mask)*(-.30),
                    'sharp_bottom_015':(1-mask)*.15,
                    'contrast_015':mask*.15+(1-mask)*(-.15),
                    'contrast_030':mask*.30+(1-mask)*(-.30)}
        with torch.inference_mode():
            score_bank={name:score(model,mask_edit(rgb,blurred,gate,1),tr,ego).cpu().numpy()
                        for name,gate in directions.items()}
        assert np.max(abs(score_bank['clean']-bank['baseline']))<2e-4
        oracle=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")
        keep=np.isfinite(oracle['oracle']); y=oracle['oracle'][keep]; source=bank['sources'][keep]
        ooc=~np.isin(source,['native','gtrs_native_top64']); valid=np.prod(oracle['components'][keep,:4],axis=1)==1
        for name,s in score_bank.items():
            s=s[keep];chosen=int(s.argmax())
            records.append(dict(token=e['token'],method=name,
                                quality=pair_accuracy(s[ooc&valid],y[ooc&valid]),
                                native=pair_accuracy(s[~ooc],y[~ooc]),
                                regret=float(y.max()-y[chosen])))
        print('TRACK_GRAPH_TUNE',i+1,len(rows),e['token'],flush=True)
    summary={name:{key:float(np.nanmean([r[key] for r in records if r['method']==name]))
                   for key in ['quality','native','regret']} for name in variants}
    base=summary['clean']
    # A validation-safe candidate cannot trade away either ranking family or regret.
    eligible=[name for name in variants if summary[name]['quality']>=base['quality'] and
              summary[name]['native']>=base['native'] and summary[name]['regret']<=base['regret']]
    selected=max(eligible,key=lambda name:(summary[name]['quality']-base['quality'])+
                 .5*(summary[name]['native']-base['native']))
    dump(OUT/'direction_tuning.json',dict(summary=summary,selected=selected,eligible=eligible,
         policy='Validation-only selection; require non-degradation of quality/native/regret; no-op included.'))
    print(json.dumps(dict(selected=selected,summary=summary),indent=2),flush=True)


def evaluate_selected():
    selection=json.loads((OUT/'direction_tuning.json').read_text())['selected']
    if selection=='clean':
        print('Selected no-op; clean test metrics are already in results.json',flush=True)
        return
    direction, region, amount=selection.rsplit('_',2)
    strength=int(amount)/100 * (1 if direction=='sharp' else -1)
    torch.set_num_threads(4)
    model=load_model().eval().requires_grad_(False)
    rows=[e for e in ROWS if e['split']=='test']
    records=[]
    for i,e in enumerate(rows):
        bank,image,tr,ego=scene_inputs(e);rgb,blurred=rgb_and_blur(image)
        with np.load(OUT/'evaluation'/f"{e['token']}.npz") as z:
            mask=torch.from_numpy(z['mask_learned'].astype('float32')).cuda()
        if region=='bottom':mask=1-mask
        with torch.inference_mode():
            selected=score(model,mask_edit(rgb,blurred,mask,strength),tr,ego).cpu().numpy()
        clean=bank['baseline']
        oracle=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")
        keep=np.isfinite(oracle['oracle']);y=oracle['oracle'][keep];source=bank['sources'][keep]
        ooc=~np.isin(source,['native','gtrs_native_top64']);valid=np.prod(oracle['components'][keep,:4],axis=1)==1
        for name,s in [('clean',clean[keep]),('selected',selected[keep])]:
            chosen=int(s.argmax())
            records.append(dict(token=e['token'],log=e['log'],method=name,
                                quality=pair_accuracy(s[ooc&valid],y[ooc&valid]),
                                native=pair_accuracy(s[~ooc],y[~ooc]),
                                regret=float(y.max()-y[chosen]),zero=float(not valid[chosen])))
        print('TRACK_GRAPH_SELECTED_TEST',i+1,len(rows),e['token'],flush=True)
    summary={name:{key:float(np.nanmean([r[key] for r in records if r['method']==name]))
                   for key in ['quality','native','regret','zero']} for name in ['clean','selected']}
    # Paired scene bootstrap is descriptive here; old test cohort has prior reuse.
    paired={name:{r['token']:r for r in records if r['method']==name} for name in ['clean','selected']}
    rng=np.random.default_rng(73);intervals={}
    for key in ['quality','native','regret']:
        delta=np.array([paired['selected'][e['token']][key]-paired['clean'][e['token']][key] for e in rows])
        samples=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
        intervals[key]=dict(mean=float(np.nanmean(delta)),ci95=np.nanpercentile(samples,[2.5,97.5]).tolist(),
                            improved_scenes=int(np.sum(delta>0 if key!='regret' else delta<0)))
    dump(OUT/'selected_test.json',dict(selection=selection,summary=summary,paired_delta=intervals,
         per_scene=records,scope='Validation-selected direction; 39 old test scenes. Exploratory, not fresh-log generalization.'))
    print(json.dumps(dict(selection=selection,summary=summary,paired_delta=intervals),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['probe','train','evaluate','tune','selected_test',
                                                                         'augment_utility','train_utility','utility_val','utility_test'])
    parser.add_argument('--train-count',type=int,default=12);parser.add_argument('--val-count',type=int,default=4)
    parser.add_argument('--test-count',type=int,default=0);parser.add_argument('--steps',type=int,default=200)
    args=parser.parse_args()
    if args.stage=='probe': probe([e for e in ROWS if e['split']=='train'][:args.train_count]+[e for e in ROWS if e['split']=='val'][:args.val_count])
    elif args.stage=='train': train(args.steps)
    elif args.stage=='evaluate': evaluate([e for e in ROWS if e['split']=='val'][:args.val_count]+[e for e in ROWS if e['split']=='test'][:args.test_count])
    elif args.stage=='tune': tune_direction()
    elif args.stage=='selected_test': evaluate_selected()
    elif args.stage=='augment_utility': augment_utility()
    elif args.stage=='train_utility': train_utility(args.steps)
    elif args.stage=='utility_val': evaluate_utility('val')
    else: evaluate_utility('test')
