"""Build a traceable trial table from PDF text plus two OCR passes.
Original measurements are kept in their published units. Unresolved readings
remain flagged; clean_data.py excludes them by default.
"""
from pathlib import Path
from collections import Counter
import json,re,unicodedata
import numpy as np
import pandas as pd
import pdfplumber,pypdfium2
from PIL import Image
from scipy import ndimage
from sklearn.neighbors import KNeighborsClassifier
ROOT=Path(__file__).resolve().parents[2]
# Fluid transitions were checked against Appendix A headings. Coordinates are
# normalised distances from the bottom of the page; a heading applies below it.
SWITCH={143:[(.705,'5606'),(.256,'JP-4')],144:[(.214,'5606')],147:[(.604,'JP-4'),(.126,'5606')],148:[(.242,'JP-4')],150:[(.75,'5606')],160:[(.555,'JP-4')],162:[(.213,'7808')],165:[(.659,'83282')],169:[(.095,'JP-8')],174:[(.471,'JP-4')],176:[(.356,'83282')],177:[(.155,'JP-4')],178:[(.489,'JP-8')],179:[(.75,'7808'),(.327,'5606')],181:[(.670,'7808'),(.359,'JP-8')],182:[(.506,'83282'),(.233,'JP-4')],183:[(.332,'JP-8')],184:[(.638,'5606'),(.421,'7808'),(.159,'JP-8')],185:[(.720,'JP-4'),(.542,'5606'),(.240,'JP-4')],186:[(.670,'83282'),(.451,'7808'),(.189,'JP-4')],187:[(.75,'83282'),(.590,'JP-8'),(.331,'5606')],188:[(.679,'JP-8'),(.427,'5606')],189:[(.677,'JP-8'),(.458,'JP-4'),(.113,'7808')],190:[(.369,'83282')],192:[(.533,'7808'),(.269,'5606')],193:[(.560,'JP-4'),(.285,'JP-8')],194:[(.156,'JP-4')]}
# Important mode transitions, including headings split into multiple OCR blocks.
MODES={143:[(.75,'spray_upstream')],150:[(.75,'spray_upstream')],153:[(.448,'stream')],159:[(.202,'spray_downstream')],160:[(.555,'spray_downstream'),(.279,'spray_upstream')],161:[(.662,'stream')],162:[(.213,'spray_upstream')],163:[(.631,'stream')],164:[(.218,'spray_downstream')],165:[(.195,'stream')],167:[(.157,'stream')],168:[(.616,'spray_upstream'),(.512,'spray_downstream')],169:[(.095,'spray_downstream')],170:[(.394,'spray_upstream'),(.117,'stream')],176:[(.356,'stream')],177:[(.360,'spray_downstream'),(.155,'stream')],178:[(.633,'spray_downstream'),(.489,'stream'),(.241,'spray_downstream')],179:[(.75,'spray_downstream'),(.513,'stream'),(.097,'spray_downstream')],180:[(.228,'stream')],181:[(.504,'spray_downstream')],182:[(.651,'stream'),(.506,'stream'),(.366,'spray_downstream')],183:[(.605,'stream'),(.462,'spray_downstream'),(.186,'stream')],184:[(.638,'spray_downstream'),(.270,'stream')],185:[(.720,'stream')],186:[(.299,'spray_downstream')],187:[(.75,'spray_downstream'),(.590,'stream'),(.462,'spray_downstream')],188:[(.679,'stream'),(.583,'spray_downstream'),(.427,'stream'),(.119,'spray_downstream')],189:[(.677,'stream'),(.578,'spray_downstream'),(.458,'stream'),(.316,'spray_downstream'),(.113,'stream')],190:[(.581,'spray_downstream'),(.369,'stream'),(.146,'spray_downstream')],191:[(.099,'stream')],192:[(.533,'stream'),(.384,'spray_downstream'),(.269,'stream'),(.151,'spray_downstream')],193:[(.560,'stream'),(.449,'spray_downstream'),(.285,'stream'),(.141,'spray_downstream')],194:[(.674,'stream')]}
FLUID_START=dict(zip(range(143,196),['5606','JP-4','5606','5606','5606','5606','JP-4','5606','5606','5606','5606','5606','5606','5606','5606','5606','5606','5606','JP-4','JP-4','7808','7808','7808','83282','83282','83282','83282','JP-8','JP-8','JP-8','JP-8','JP-8','JP-4','JP-4','83282','JP-4','7808','5606','5606','JP-8','JP-4','JP-8','JP-8','JP-4','83282','5606','5606','7808','83282','83282','5606','JP-8','JP-4']))
MODE_START=dict(zip(range(143,196),['spray_upstream']*10+['spray_upstream','stream','stream','stream','stream','stream','stream','spray_downstream','spray_upstream','stream','spray_upstream','stream','spray_downstream','stream','stream','stream','spray_downstream','spray_downstream','stream','stream','stream','stream','stream','stream','stream','stream','spray_downstream','spray_downstream','stream','spray_downstream','spray_downstream','stream','stream','stream','spray_downstream','spray_downstream','spray_downstream','stream','spray_downstream','stream','spray_downstream','spray_downstream','stream']))
DATE_START={143:'1987-08-26',144:'1987-08-28',145:'1987-08-31',146:'1987-09-15',147:'1987-09-15',148:'1987-09-17',149:'1987-09-18',150:'1987-11-17',151:'1987-11-18',152:'1987-11-19',153:'1987-11-20',154:'1988-01-20',155:'1988-01-22',156:'1988-01-27',157:'1988-01-28',158:'1988-02-01',159:'1988-02-02',160:'1988-02-03',161:'1988-02-04',162:'1988-02-08',163:'1988-02-09',164:'1988-02-17',165:'1988-02-19',166:'1988-02-22',167:'1988-02-23',168:'1988-02-24',169:'1988-02-25',170:'1988-02-26',171:'1988-02-29',172:'1988-03-01',173:'1988-03-01',174:'1988-03-02',175:'1988-03-04',176:'1988-03-07',177:'1988-03-08',178:'1988-03-31',179:'1988-03-31',180:'1988-04-01',181:'1988-04-04',182:'1988-04-04',183:'1988-04-05',184:'1988-04-07',185:'1988-04-08',186:'1988-04-22',187:'1988-04-25',188:'1988-04-25',189:'1988-04-26',190:'1988-04-26',191:'1988-04-26',192:'1988-04-28',193:'1988-04-28',194:'1988-04-28',195:'1988-04-29'}
DATE_CHANGE={144:[(.214,'1987-08-31')],145:[(.183,'1987-09-09')],147:[(.126,'1987-09-17')],148:[(.242,'1987-09-18')],150:[(.217,'1987-11-18')],151:[(.359,'1987-11-19')],152:[(.323,'1987-11-20')],153:[(.448,'1988-01-20')],154:[(.622,'1988-01-21'),(.158,'1988-01-22')],155:[(.622,'1988-01-26')],156:[(.276,'1988-01-28')],157:[(.618,'1988-01-29')],158:[(.132,'1988-02-02')],159:[(.202,'1988-02-03')],160:[(.279,'1988-02-04')],161:[(.662,'1988-02-05'),(.154,'1988-02-08')],162:[(.395,'1988-02-09')],163:[(.631,'1988-02-12')],164:[(.242,'1988-02-19')],165:[(.195,'1988-02-22')],166:[(.215,'1988-02-23')],167:[(.198,'1988-02-24')],169:[(.095,'1988-02-26')],170:[(.117,'1988-02-29')],173:[(.645,'1988-03-02')],174:[(.675,'1988-03-03'),(.117,'1988-03-04')],175:[(.402,'1988-03-07')],176:[(.522,'1988-03-08')],177:[(.671,'1988-03-15'),(.183,'1988-03-31')],179:[(.545,'1988-04-01')],180:[(.257,'1988-04-04')],182:[(.679,'1988-04-05')],183:[(.627,'1988-04-07')],184:[(.677,'1988-04-08')],185:[(.578,'1988-04-22')],186:[(.478,'1988-04-25')],188:[(.289,'1988-04-26')],191:[(.512,'1988-04-27'),(.301,'1988-04-28')],194:[(.674,'1988-04-29')]}

def state_at(page,y,events,current):
 for cutoff,value in sorted(events.get(page,[]),reverse=True):
  if y<cutoff:current=value
 return current

def number(text,field):
 s=unicodedata.normalize('NFKD',str(text)).encode('ascii','ignore').decode().strip()
 s=s.translate(str.maketrans({'O':'0','o':'0','I':'1','l':'1','L':'1'}))
 s=re.sub(r'[^0-9.,: ]','',s).strip();s=re.sub(r'(?<=\d)[,:](?=\d)','.',s);s=s.replace(' ','')
 if not s or s.count('.')>1:return None
 if field in [1,3]:s=s.replace('.','') # Published air/surface temperatures are integer F.
 if field==2 and '.' not in s and len(s)==4:s=s[:-2]+'.'+s[-2:]
 try:v=float(s)
 except ValueError:return None
 ranges=[(0,40),(60,900),(3,25),(250,1800),(.01,100)]
 lo,hi=ranges[field]
 return round(v,4) if lo<=v<=hi else None

def glyph(image,xc,y):
 a=np.asarray(image);h,w=a.shape
 left,right=int((xc-.018)*w),int((xc+.018)*w);top,bottom=int((1-y-.010)*h),int((1-y+.010)*h)
 roi=a[top:bottom,left:right]<180
 labels,count=ndimage.label(roi)
 objs=ndimage.find_objects(labels)
 candidates=[]
 for i,obj in enumerate(objs):
  if obj is None:continue
  yy,xx=obj;area=int((labels[obj]==i+1).sum());cy=(yy.start+yy.stop)/2
  if area>=7 and yy.stop-yy.start>=5:candidates.append((abs(cy-roi.shape[0]/2),area,obj))
 if not candidates:return None
 _,_,obj=min(candidates,key=lambda t:(t[0],-t[1]));g=roi[obj].astype('uint8')*255
 return np.asarray(Image.fromarray(g).resize((16,24))).reshape(-1)/255

pdf=pdfplumber.open(ROOT/'INSANEDOC.pdf');raster=pypdfium2.PdfDocument(str(ROOT/'INSANEDOC.pdf'))
row_specs={p['page']:p for p in json.loads((ROOT/'data/input/numerical/models_transcription/extraction/rows.json').read_text())}
records=[];training=[];labels=[];fluid='5606';mode='spray_upstream';location='unknown';article='simple_duct'
for n in range(143,196):
 page=pdf.pages[n-1];im=raster[n-1].render(scale=3).to_pil().convert('L')
 xs=row_specs[n]['xs'];fx=xs[3]+.110
 blocks_by_source={name:json.loads((ROOT/path/f'page-{n}.json').read_text()) for name,path in [('whole',Path('analysis/ocr')),('bands',Path('analysis/ocr/bands'))]}
 words=page.extract_words(x_tolerance=3,y_tolerance=3)
 source_rows=[]
 for word in words:
  # For outcomes only, trusted exact F/N glyphs in the published outcome column.
  if word['text'] in ['F','N'] and abs((word['x0']+word['x1'])/2/page.width-fx)<.04:
   source_rows.append((1-(word['top']+word['bottom'])/2/page.height,int(word['text']=='F')))
 candidates=json.loads((ROOT/f'data/input/numerical/models_transcription/extraction/rows_complete/page-{n}.json').read_text())
 day=DATE_START[n]
 fluid=FLUID_START[n];mode=MODE_START[n]
 for r in candidates:
  y=r['y'];bs=r['blocks'];raw=' | '.join(b['text'] for b in sorted(bs,key=lambda b:b['x']))
  fluid=state_at(n,y,SWITCH,fluid);mode=state_at(n,y,MODES,mode);day=state_at(n,y,DATE_CHANGE,DATE_START[n])
  if n>=150:article='high_realism'
  if n>=150 and mode=='stream':
   matches=re.findall(r'(?:LOCATION|location|position|Tocation|loc)\s*[,:.]?\s*([1-6])',raw)
   if matches and len(raw)<65:location=matches[-1]
  if mode!='stream':location='not_applicable'
  # Each reading has four measurement columns. OCR passes are votes, not trials.
  readings=[];conflicts=[];bounds=[.14,(xs[0]+xs[1])/2,(xs[1]+xs[2])/2,(xs[2]+xs[3])/2,xs[3]+.075]
  sources={'row':bs}
  nearwords=[w for w in words if abs(1-(w['top']+w['bottom'])/2/page.height-y)<.006]
  line=' '.join(w['text'] for w in sorted(nearwords,key=lambda w:w['x0']))
  direct=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s+(\d+)\s+(\d+(?:\.\d+)?)\s+(\d+)\s+([FN])(?:\s+[\"\',]?(\d+(?:\.\d+)?))?\s*',line)
  if direct:
   sources['pdf_text']=[{'text':direct.group(j+1),'x':xs[j]-.005,'w':.01} for j in range(4)]
  for name,items in blocks_by_source.items():sources[name]=[b for b in items if abs(b['y']+b['h']/2-y)<.006 and b['h']<.03]
  for field in range(4):
   votes=[]
   for name,items in sources.items():
    values=[number(b['text'],field) for b in items if bounds[field]<=b['x']+b['w']/2<bounds[field+1] and b['w']<.13]
    values=[v for v in values if v is not None]
    if values:votes.extend(set(values))
   if votes:
    counts=Counter(votes);value,count=counts.most_common(1)[0];readings.append(value)
    if len(counts)>1 and count<2:conflicts.append(f'uncertain_numeric_{field}')
   else:readings.append(None)
  if sum(v is not None for v in readings)<2 or (sum(v is not None for v in readings)<4 and re.search(r'[A-Za-z]{5}',raw)):continue # headings and page furniture
  nearest=[(abs(sy-y),lab) for sy,lab in source_rows if abs(sy-y)<.006]
  outcome=min(nearest)[1] if nearest else None;outcome_source='pdf_text' if nearest else ''
  delays=[];symbol_votes=[]
  for name,items in sources.items():
   for b in items:
    if fx+.05<b['x']<fx+.2 and b['w']<.09:
     val=number(b['text'],4)
     if val is not None:delays.append(val)
    if abs(b['x']+b['w']/2-fx)<.025:
     t=re.sub('[^A-Z]','',b['text'].upper())
     if t in ['F','N']:symbol_votes.append(int(t=='F'))
  delay=Counter(delays).most_common(1)[0][0] if delays else None
  if outcome is None and symbol_votes:outcome=Counter(symbol_votes).most_common(1)[0][0];outcome_source='ocr_symbol'
  if outcome is None and delay is not None:outcome=1;outcome_source='recorded_ignition_delay'
  g=glyph(im,fx,y)
  if g is not None and outcome is not None and (outcome_source=='pdf_text' or len(symbol_votes)>=2):training.append(g);labels.append(outcome)
  records.append(dict(pdf_page=n,appendix_page=f'A-{n-142}',source_y=y,fluid_type=fluid,apparatus=article,injection_mode=mode,injection_location=location,test_day=day,air_velocity_ft_s=readings[0],air_temp_F=readings[1],air_pressure_psia=readings[2],surface_temp_F=readings[3],ignition=outcome,ignition_delay_s=delay,outcome_reading_method=outcome_source,transcription_notes=';'.join(conflicts),raw_row_text=raw,_glyph=g))
 print('read page',n,flush=True)
classifier=KNeighborsClassifier(n_neighbors=5,weights='distance').fit(np.array(training),np.array(labels))
for r in records:
 if r['ignition'] is None and r['_glyph'] is not None:
  probs=classifier.predict_proba(r['_glyph'][None,:])[0];r['ignition']=int(classifier.classes_[np.argmax(probs)]);r['outcome_reading_method']='glyph_ocr'
  if max(probs)<.90:r['transcription_notes']+=';uncertain_fire_symbol'
 r.pop('_glyph')
 # Conflicting recorded delay/symbol is retained for explicit review.
 if r['ignition']==0 and r['ignition_delay_s'] is not None:r['transcription_notes']+=';delay_on_nonfire_check_scan'
 r['trial_id']=f"AFWAL88_P{r['pdf_page']}_Y{round(r['source_y']*100000):05d}"
 r['source_document']='AFWAL-TR-88-2101 (INSANEDOC.pdf)'
 r['heating_method']='resistance' if 146<=r['pdf_page']<=149 and (r['pdf_page']>146 or r['source_y']<.554) else 'hot_air'
 r['duct_configuration']='realistic_duct' if r['apparatus']=='high_realism' else ('bare' if r['pdf_page']==143 or r['pdf_page']==144 and r['source_y']>.633 or 146<=r['pdf_page']<=147 and (r['pdf_page']!=146 or r['source_y']<.554) and (r['pdf_page']!=147 or r['source_y']>.126) else 'clamp')
 r['orientation']='vertical' if r['pdf_page']==145 and r['source_y']<.183 or r['pdf_page']==146 and r['source_y']>.554 or r['apparatus']=='high_realism' else 'horizontal'
 r['baffle_present']=int(r['pdf_page']>191 or r['pdf_page']==191 and r['source_y']<.301)
 if r['pdf_page']>=194 and r['test_day']=='1988-04-29':r['baffle_present']=0
 r['bleed_air_flow']='off' if r['pdf_page']==191 and .34<r['source_y']<.512 else 'on'
 r['extraction_status']='provisional_multi_pass_transcription'
 r['transcription_notes']=r['transcription_notes'].strip(';')
df=pd.DataFrame(records)
# Explicit metadata overrides for short/misread headings, preserving source order.
location_events={153:[(.435,'1'),(.189,'2')],154:[(.607,'2'),(.50,'3')],155:[(.611,'4'),(.318,'5')],156:[(.714,'5'),(.536,'6'),(.276,'3')],157:[(.75,'3')],158:[(.714,'3'),(.246,'5')],159:[(.75,'5'),(.567,'3')],161:[(.636,'1'),(.504,'2'),(.390,'3'),(.256,'4'),(.124,'5')],162:[(.637,'6'),(.510,'5')],163:[(.607,'1'),(.535,'2'),(.438,'3'),(.269,'4'),(.170,'5')],164:[(.679,'6'),(.613,'3')],165:[(.172,'1')],166:[(.583,'2'),(.485,'3'),(.322,'4'),(.189,'5')],167:[(.697,'6'),(.584,'3'),(.157,'3')],170:[(.117,'1')],171:[(.75,'1'),(.501,'2'),(.343,'3'),(.199,'4')],172:[(.693,'2'),(.463,'4'),(.276,'5'),(.147,'6')],173:[(.620,'6'),(.432,'1')],174:[(.75,'1')],176:[(.356,'3')],177:[(.649,'3'),(.155,'5')],178:[(.489,'5')],179:[(.513,'3')],180:[(.228,'3')],181:[(.670,'3')],182:[(.651,'5'),(.506,'3')],183:[(.605,'5'),(.186,'5')],184:[(.270,'3'),(.159,'5')],185:[(.720,'5'),(.542,'3'),(.240,'5')],186:[(.670,'3'),(.451,'3')],187:[(.590,'5')],188:[(.679,'5'),(.427,'3')],189:[(.677,'5'),(.458,'5'),(.113,'3')],190:[(.369,'3')],191:[(.099,'3')],192:[(.533,'3'),(.269,'3')],193:[(.560,'5'),(.285,'5')],194:[(.674,'5'),(.156,'5')]}
loc='unknown'
for idx,r in df.iterrows():
 loc=state_at(int(r.pdf_page),r.source_y,location_events,loc)
 df.at[idx,'injection_location']=loc if r.injection_mode=='stream' else 'not_applicable'
# The PDF's 8/27/88 header interrupts the 1987 checkout sequence; retain a note
# rather than representing it as an independently verified calendar date.
df.loc[(df.pdf_page==143)&(df.source_y<.256),'transcription_notes']+=';source_date_year_inconsistent'
# Align transitions to the individual-row heading OCR, rather than approximate
# full-page boxes. This also recovers short headings missed in the first pass.
def header_events(page):
 fluid_events=[];mode_events=[];loc_events=[]
 for heading in json.loads((ROOT/f'data/input/numerical/models_transcription/extraction/rows_complete/page-{page}.json').read_text()):
  text=' '.join(b['text'] for b in heading['blocks']).upper()
  text=text.replace('JP:4','JP-4').replace('JP=4','JP-4').replace('JP.4','JP-4')
  found=set(re.findall(r'(?<![0-9])(5606|83282|7808|JP-[48])(?![0-9])',text))
  is_header=any(token in text for token in ['SPRAY','STREAM','LOCATION','POSITION','DRIP'])
  if not is_header:continue
  if len(found)==1:fluid_events.append((heading['y'],next(iter(found))))
  has_stream='STREAM' in text.replace('UPSTREAM','').replace('DOWNSTREAM','') or 'DRIP' in text
  has_spray='SPRAY' in text
  directions=('UPSTREAM' in text)+('DOWNSTREAM' in text)
  if len(found)<=1:
   if has_stream and not has_spray:mode_events.append((heading['y'],'stream'))
   elif has_spray and not has_stream and directions==1:mode_events.append((heading['y'],'spray_upstream' if 'UPSTREAM' in text else 'spray_downstream'))
   elif not has_spray and ('LOCATION' in text or 'POSITION' in text):mode_events.append((heading['y'],'stream'))
  loc=re.search(r'(?:LOCATION|POSITION)\s*([1-6])(?!\s*[,A-Z0-9]\s*[1-6])',text)
  if loc and not has_spray:loc_events.append((heading['y'],loc.group(1)))
 return fluid_events,mode_events,loc_events

def merge_events(manual,automatic):
 return sorted([(y,v) for y,v in manual if not any(v==av and abs(y-ay)<.05 for ay,av in automatic)]+automatic,reverse=True)
for page,indices in df.groupby('pdf_page',sort=True).groups.items():
 fe,me,le=header_events(page)
 fe=merge_events(SWITCH.get(page,[]),fe);me=merge_events(MODES.get(page,[]),me);le=merge_events(location_events.get(page,[]),le)
 for index in indices:
  y=df.at[index,'source_y']
  df.at[index,'fluid_type']=state_at(page,y,{page:fe},FLUID_START[page])
  mode=state_at(page,y,{page:me},MODE_START[page]);df.at[index,'injection_mode']=mode
  if mode=='stream':
   df.at[index,'injection_location']=state_at(page,y,{page:le},df.at[index,'injection_location'])
  else:df.at[index,'injection_location']='not_applicable'
# Resolve the published year typo conservatively for day grouping, and preserve
# its source note. Keep continuation records in the same day group.
df.loc[(df.pdf_page==143)&(df.source_y<.256),'test_day']='1987-08-27'
df.loc[(df.pdf_page==144)&(df.source_y>.633),'test_day']='1987-08-27'
df.loc[(df.pdf_page==146)&(df.source_y>.554),'test_day']='1987-09-09'
df.loc[(df.pdf_page==169)&(df.source_y>.643),'test_day']='1988-02-24'
# Manually verified noisy page: use exact published values, not OCR guesses.
manual=json.loads((ROOT/'data/input/numerical/models_transcription/extraction/manual_page_144.json').read_text())
idx=df.index[df.pdf_page==144].tolist()
if len(idx)!=len(manual):raise ValueError(('Page 144 row count',len(idx),len(manual)))
for i,values in zip(idx,manual):
 for key,value in zip(['air_velocity_ft_s','air_temp_F','air_pressure_psia','surface_temp_F','ignition','ignition_delay_s'],values):df.at[i,key]=value
 df.at[i,'transcription_notes']=''
 df.at[i,'extraction_status']='page_visually_transcribed_and_checked'
 df.at[i,'outcome_reading_method']='visual_transcription'
# Excess decimal places are an OCR artefact; keep them for review, never round silently.
for column in ['air_velocity_ft_s','air_pressure_psia']:
 mask=df[column].notna() & (abs(df[column]*100-np.round(df[column]*100))>.00001)
 df.loc[mask,'transcription_notes']+=';uncertain_numeric_precision'
df.to_csv(ROOT/'data/input/numerical/models_transcription/insanedoc_input.csv',index=False)
print('INPUT',len(df),'fluid counts',df.fluid_type.value_counts().to_dict())
print('notes',df.transcription_notes.value_counts().head(10).to_dict())
