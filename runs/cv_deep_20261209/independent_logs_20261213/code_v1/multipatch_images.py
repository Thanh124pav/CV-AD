"""Original current-image crops, context and four cameras; no future/GT inputs."""
from multipatch_labels import OUT,ROOT,P,dump,save
import json,numpy as np
from PIL import Image

def main():
 dest=OUT/'inputs';dest.mkdir(exist_ok=True);rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes'];cams=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
 for n,e in enumerate(rows):
  path=dest/f"{e['token']}.npz"
  if path.exists():continue
  p=np.load(ROOT/'scenes'/e['token']/'profiles.npz');regions=json.loads(str(p['top_regions']));images={i:Image.open(P/'data/sensor_blobs'/e['images'][c]).convert('RGB').resize((1148,672)) for i,c in enumerate(cams)};crops=[];geometry=[]
  for r in regions:
   x,y=r['x'],r['y'];im=images[r['camera']];patch=np.array(im.crop((x,y,x+56,y+56)));cx=int(np.clip(x+28-56,0,1148-112));cy=int(np.clip(y+28-56,0,672-112));context=np.array(im.crop((cx,cy,cx+112,cy+112)).resize((56,56),Image.Resampling.BILINEAR));crops.append(np.concatenate([patch,context],axis=2).transpose(2,0,1));geometry.append(np.r_[np.eye(4)[r['camera']],(x+28)/1148,(y+28)/672])
  global_images=np.stack([np.array(images[i].resize((96,56),Image.Resampling.BILINEAR)).transpose(2,0,1) for i in range(4)]);b=np.load(ROOT/'banks'/f"{e['token']}.npz");save(path,patches=np.stack(crops),global_images=global_images,geometry=np.array(geometry,dtype='float32'),ego=b['ego'][-1].astype('float32'));print('INPUTS',n+1,flush=True)
 dump(OUT/'INPUTS_DONE.json',dict(scenes=len(rows),patches='5x6x56x56 currentRGBcrop+112context downsampled',global_images='4x3x56x96',geometry='camera_onehot+normalizedcenter',future_or_oracle_inputs=False))

if __name__=='__main__':main()
