"""GTRS-Aug transfer of frozen DrivoR-selected local image interventions."""
from common import *
OUT=R/'paper_visual_interactions_20261211'
from gtrs_real import load_model,compose,interpolate
from PIL import Image
import cv2
CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']

def gtrs_image(e,regions=None,visibility=None):
 ims={cam:np.asarray(Image.open(P/'data/sensor_blobs'/e['images'][cam]).convert('RGB')).copy() for cam in ['CAM_L0','CAM_F0','CAM_R0']}
 if regions is not None:
  for cam in [0,2,3]:
   name=CAMS[cam];raw=ims[name];h,w=raw.shape[:2];scaled=np.asarray(Image.fromarray(raw).resize((1148,672))).astype('float32')/255;blur=cv2.GaussianBlur(scaled,(19,19),3,borderType=cv2.BORDER_REFLECT_101);gate=np.zeros((672,1148),np.float32)
   for r,a in zip(regions,visibility):
    if r['camera']!=cam or a==0:continue
    side=r['side'];t=np.arange(side);f=np.minimum(np.minimum((t+1)/3,(side-t)/3),1);gate[r['y']:r['y']+side,r['x']:r['x']+side]+=a*f[:,None]*f[None]
   if gate.any():
    delta=np.clip(scaled+gate[...,None]*(scaled-blur),0,1)-scaled;delta=cv2.resize(delta,(w,h),interpolation=cv2.INTER_LINEAR);ims[name]=np.rint(np.clip(raw.astype('float32')/255+delta,0,1)*255).astype('uint8')
 image=np.concatenate([ims['CAM_L0'][28:-28,416:-416],ims['CAM_F0'][28:-28],ims['CAM_R0'][28:-28,416:-416]],1);return torch.from_numpy(cv2.resize(image,(2048,512))).permute(2,0,1)[None].float().cuda()/255

@torch.inference_mode()
def main():
 while not (OUT/'GPU_DONE.json').exists() or not (OUT/'TEST_PREDICTIONS_DONE.json').exists():time.sleep(15)
 model=load_model();h=model._trajectory_head;vocab=h.vocab.detach()[None];rows=[e for e in json.loads((OUT/'data/manifest.json').read_text())['scenes'] if e['split']=='test' and e['dense5']];folder=OUT/'gtrs';folder.mkdir(exist_ok=True)
 for e in rows:
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load(OUT/'banks'/f"{e['token']}.npz");p=np.load(OUT/'predictions/test'/f"{e['token']}.npz");regions=json.loads(str(p['top_regions']));vis=p['adaptive_visibility'];ego=torch.from_numpy(np.r_[b['ego'][-1,7:11],b['ego'][-1,3:7]]).float().cuda()[None];status=model._status_encoding(ego)[:,None];common=torch.tensor(interpolate(b['trajectories']),device='cuda')[None];context=torch.cat([vocab,common],1);embedded=h.encoder(h.pos_embed(context.flatten(-2)));scores=[]
  for edit in [False,True]:
   image=gtrs_image(e,regions,vis) if edit else gtrs_image(e);dic=model.img_feat_blc_dict(image);memory=dic['avg_feat']+model._keyval_embedding.weight[None];features=h.transformer(embedded,memory)+status;logits={k:head(features).squeeze(-1) for k,head in h.heads.items()};scores.append(compose(logits)[0,len(vocab[0]):].cpu().numpy())
  tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,methods=np.array(['original','transferred_adaptive']),scores=np.array(scores),edited_visible_regions=np.array(sum(r['camera'] in [0,2,3] and a!=0 for r,a in zip(regions,vis))))
  tmp.replace(target);print('PAPER_GTRS_TRANSFER',e['token'],flush=True)
 dump(OUT/'GTRS_DONE.json',dict(scenes=len(rows),scope='Same local physical image-space profile transferred from DrivoR selector; official GTRS3-camera preprocessing preserved. No GTRS-specific feature search or retraining; not universal scorer claim.'))

if __name__=='__main__':main()
