from pathlib import Path
import json,re,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
allrows=[];counts=[]
for n in range(143,196):
 base=json.loads((root/f'ocr/page-{n}.json').read_text());bands=json.loads((root/f'ocr/bands/page-{n}.json').read_text())
 # Header identifies each numeric column. Preserve every OCR block for audit.
 header=[b for b in base if b['y']>.74 and 'TEMP' in b['text'].upper() and .27<b['x']<.38]
 x=header[0]['x']+.01 if header else (.35 if n%2 else .30)
 cutoff=min([b['y'] for b in base if .70<b['y']<.79 and re.search('N.*no|N.*00',b['text'],re.I)] or [.74])-.004
 candidates=[b for b in bands if abs((b['x']+b['w']/2)-(x+.015))<.035 and b['w']<.085 and b['h']<.027 and .07<b['y']<cutoff and re.search(r'\d',b['text'])]
 candidates.sort(key=lambda b:-(b['y']+b['h']/2))
 groups=[]
 for b in candidates:
  yc=b['y']+b['h']/2
  if groups and abs(np.mean([z['y']+z['h']/2 for z in groups[-1]])-yc)<.007:groups[-1].append(b)
  else:groups.append([b])
 rows=[]
 for i,g in enumerate(groups):
  yc=float(np.median([b['y']+b['h']/2 for b in g]));obs=[b for b in bands if abs(b['y']+b['h']/2-yc)<.006 and b['w']<.13 and b['h']<.028];obs.sort(key=lambda b:b['x'])
  strings=[]
  for b in obs:
   if not strings or b['text']!=strings[-1]:strings.append(b['text'])
  rows.append(dict(pdf_page=n,estimated_row=i+1,y_center=yc,air_temperature_ocr=' / '.join(sorted(set(b['text'] for b in g))),row_ocr=' | '.join(strings),status='OCR_candidates_require_review'))
 allrows.extend(rows);counts.append(dict(pdf_page=n,row_candidates=len(rows),airtemp_column_x=x,cutoff=cutoff))
pd.DataFrame(allrows).to_csv(root/'data/appendix_ocr_row_candidates.csv',index=False)
pd.DataFrame(counts).to_csv(root/'data/appendix_ocr_counts.csv',index=False)
print('ROWS',len(allrows));print([(r['pdf_page'],r['row_candidates']) for r in counts])
