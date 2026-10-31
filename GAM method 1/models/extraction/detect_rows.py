from pathlib import Path
import json
import numpy as np
import pypdfium2 as pdfium
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
pdf=pdfium.PdfDocument(str(ROOT/'INSANEDOC.pdf'))
allpages=[];thumbs=[]
for n in range(143,196):
 im=pdf[n-1].render(scale=3).to_pil().convert('L');a=np.array(im);h,w=a.shape
 obs=json.loads((ROOT/f'analysis/ocr/page-{n}.json').read_text())
 headers=[b for b in obs if b['y']>.745 and b['x']<.48 and len(b['text'])<9]
 xs=[]
 for left,right,default in [(.15,.27,.21),(.27,.385,.32),(.385,.48,.41)]:
  group=[b for b in headers if left<b['x']<right and b['text'].upper().replace(':','').replace('.','') in ['AIR','ATR','A1R','AlR','A!R']]
  if group:
   b=max(group,key=lambda z:z['y']);xs.append(b['x']+b['w']/2)
  else:
   group=[b for b in headers if left<b['x']<right and b['text'].upper().startswith('V')]
   b=max(group,key=lambda z:z['y']) if group else None
   xs.append(b['x']+.024 if b else default+.024)
 duct=[b for b in obs if b['y']>.74 and b['text'].upper()=='DUCT']
 xs+=[duct[0]['x']+duct[0]['w']/2 if duct else xs[2]+.105]
 if n in [170,172]:xs=[.203,.315,.385,.497]
 if n==186:xs=[.218,.332,.407,.514]
 allruns=[]
 for x in xs:
  roi=a[:,int((x-.025)*w):int((x+.025)*w)]
  signal=(roi<175).sum(axis=1)>=2
  signal[:int(.245*h)]=False;signal[int(.93*h):]=False
  changes=np.diff(np.r_[False,signal,False].astype(int));runs0=list(zip(np.where(changes==1)[0],np.where(changes==-1)[0]))
  merged=[]
  for lo,hi in runs0:
   if merged and lo-merged[-1][1]<=3:merged[-1]=(merged[-1][0],hi)
   else:merged.append((lo,hi))
  allruns.extend((lo,hi) for lo,hi in merged if 6<=hi-lo<=40)
 allruns.sort(key=lambda z:(z[0]+z[1])/2)
 groups=[]
 for run in allruns:
  mid=sum(run)/2
  if groups and abs(np.median([sum(z)/2 for z in groups[-1]])-mid)<9:groups[-1].append(run)
  else:groups.append([run])
 runs=[(int(np.median([z[0] for z in g])),int(np.median([z[1] for z in g]))) for g in groups]
 ys=[1-(lo+hi)/2/h for lo,hi in runs]
 allpages.append(dict(page=n,ys=ys,xs=xs))
 rgb=im.convert('RGB');dr=ImageDraw.Draw(rgb)
 for lo,hi in runs:dr.rectangle((int(xs[0]*w)-80,lo,int(xs[3]*w)+80,hi),outline='red',width=2)
 rgb.thumbnail((370,490));tile=Image.new('RGB',(390,520),'white');tile.paste(rgb,(0,22));ImageDraw.Draw(tile).text((5,4),f'PDF {n}: {len(ys)} candidates',fill='black');thumbs.append(tile)
 print(n,len(ys))
 if n in [143,144,158,170]:rgb.save(ROOT/f'data/input/visual/models_transcription/extraction/detect-{n}.png')
(ROOT/'data/input/numerical/models_transcription/extraction/rows.json').write_text(json.dumps(allpages,indent=2))
for start in range(0,len(thumbs),12):
 ims=thumbs[start:start+12];can=Image.new('RGB',(1560,520*3),'#ddd')
 for i,im in enumerate(ims):can.paste(im,((i%4)*390,(i//4)*520))
 can.save(ROOT/f'data/input/visual/models_transcription/extraction/contact-{start//12+1}.jpg')
print('TOTAL',sum(len(p['ys']) for p in allpages))
