'use strict';
let state=null, metadata=null;
const $=id=>document.getElementById(id);
const fmt=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):'—';
const percent=n=>`${fmt(n*100,1)}%`;
const ids=['surface_C','air_C','velocity_m_s','pressure_kPa_abs','curve_min_C','curve_max_C'];
const defaults={surface_C:650,air_C:48.888889,velocity_m_s:.6096,pressure_kPa_abs:99.284505,curve_min_C:550,curve_max_C:800};
const colors={ode:'#167b9e',logistic:'#d47c38'};
function chart(id,x,series,options={}){
 const host=$(id),W=options.compact?470:940,H=options.compact?230:330;
 const margin={l:58,r:18,t:16,b:45},innerW=W-margin.l-margin.r,innerH=H-margin.t-margin.b;
 let xlo=options.xlo??Math.min(...x),xhi=options.xhi??Math.max(...x);
 let ylo=options.ylo??0,yhi=options.yhi??Math.max(...series.flatMap(s=>s.y))*1.06;
 if(xhi<=xlo)xhi=xlo+1;if(yhi<=ylo)yhi=ylo+1;
 const X=v=>margin.l+(v-xlo)/(xhi-xlo)*innerW,Y=v=>margin.t+innerH-(v-ylo)/(yhi-ylo)*innerH;
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${options.label||id}"><rect x="${margin.l}" y="${margin.t}" width="${innerW}" height="${innerH}" fill="#fff"/>`;
 if(options.shading){let start=null;for(let i=0;i<x.length;i++){if(options.shading[i]&&start===null)start=i;if(start!==null&&(!options.shading[i]||i===x.length-1)){const end=options.shading[i]?i:Math.max(start,i-1);svg+=`<rect x="${X(x[start])}" y="${margin.t}" width="${Math.max(1,X(x[end])-X(x[start]))}" height="${innerH}" fill="#fbefdc" opacity=".65"/>`;start=null;}}}
 for(let i=0;i<=4;i++){const y=ylo+(yhi-ylo)*i/4;svg+=`<line x1="${margin.l}" x2="${W-margin.r}" y1="${Y(y)}" y2="${Y(y)}" stroke="#e5edef"/><text x="${margin.l-9}" y="${Y(y)+4}" text-anchor="end" font-size="11" fill="#70818b">${fmt(y,yhi<=1.2?2:0)}</text>`;}
 for(let i=0;i<=5;i++){const v=xlo+(xhi-xlo)*i/5;svg+=`<text x="${X(v)}" y="${H-24}" text-anchor="middle" font-size="11" fill="#70818b">${fmt(v,options.compact?2:0)}</text>`;}
 for(const line of options.vlines||[]){if(line.value>=xlo&&line.value<=xhi)svg+=`<line x1="${X(line.value)}" x2="${X(line.value)}" y1="${margin.t}" y2="${H-margin.b}" stroke="${line.color||'#566671'}" stroke-width="1.5" stroke-dasharray="5 5"/>`;}
 for(const line of options.hlines||[]){if(line.value>=ylo&&line.value<=yhi)svg+=`<line x1="${margin.l}" x2="${W-margin.r}" y1="${Y(line.value)}" y2="${Y(line.value)}" stroke="#8a9ca5" stroke-dasharray="4 5"/>`;}
 for(const s of series){const points=s.y.map((v,i)=>`${X(x[i])},${Y(v)}`).join(' ');svg+=`<polyline points="${points}" stroke="${s.color}" stroke-width="2.8" fill="none" stroke-linejoin="round"/>`;}
 if(options.points)options.points.x.forEach((v,i)=>{if(v>=xlo&&v<=xhi){const fire=options.points.y[i]===1;svg+=`<circle cx="${X(v)}" cy="${Y(fire?.97:.03)}" r="2.4" fill="${fire?'#485e69':'white'}" stroke="#485e69" opacity=".55"/>`;}});
 svg+=`<text x="${margin.l+innerW/2}" y="${H-2}" text-anchor="middle" font-size="12" fill="#667b87">${options.xlabel||''}</text><text transform="translate(14,${margin.t+innerH/2}) rotate(-90)" text-anchor="middle" font-size="11" fill="#667b87">${options.ylabel||''}</text><line id="cursor" x1="0" x2="0" y1="${margin.t}" y2="${H-margin.b}" stroke="#abc2cb" visibility="hidden"/><rect class="hover-area" x="${margin.l}" y="${margin.t}" width="${innerW}" height="${innerH}" fill="transparent"/></svg><div class="tooltip" hidden></div>`;
 host.innerHTML=svg;
 const area=host.querySelector('.hover-area'),tip=host.querySelector('.tooltip'),cursor=host.querySelector('#cursor');
 area.addEventListener('mousemove',e=>{const rect=host.querySelector('svg').getBoundingClientRect(),vx=(e.clientX-rect.left)*W/rect.width;const query=xlo+(vx-margin.l)/innerW*(xhi-xlo);let nearest=0;for(let i=1;i<x.length;i++)if(Math.abs(x[i]-query)<Math.abs(x[nearest]-query))nearest=i;tip.textContent=`${fmt(x[nearest],2)} ${options.compact?'s':'°C'}\n`+series.map(s=>`${s.name}: ${options.probability?percent(s.y[nearest]):fmt(s.y[nearest],3)}`).join('\n');tip.hidden=false;tip.style.left=`${Math.min(e.clientX-rect.left+12,rect.width-170)}px`;tip.style.top='18px';cursor.setAttribute('x1',X(x[nearest]));cursor.setAttribute('x2',X(x[nearest]));cursor.setAttribute('visibility','visible');});
 area.addEventListener('mouseleave',()=>{tip.hidden=true;cursor.setAttribute('visibility','hidden');});
}
function thresholdLabel(b){if(b.temperature_C!==null)return `${fmt(b.temperature_C,1)} °C`;return b.status==='at_or_below_0_C'?'≤ 0 °C':'Not found ≤ 1500 °C';}
function render(){
 const d=state,t=d.trajectory,c=d.curves;
 renderBoundary(d);
 $('odeProb').textContent=percent(d.ode_probability);$('lrProb').textContent=percent(d.logistic_probability);$('boundary').textContent=thresholdLabel(d.boundary);
 $('support').textContent=d.support.message;$('support').className='support'+(d.support.within_individual_ranges?'':' warning');
 const lines=[{value:d.conditions.surface_C,color:'#bdcbd1'}];if(d.boundary.temperature_C!==null)lines.push({value:d.boundary.temperature_C});
 chart('probability-chart',c.temperature_C,[{name:'Coupled ODE',y:c.ode,color:colors.ode},{name:'Logistic',y:c.logistic,color:colors.logistic}],{ylo:0,yhi:1,xlabel:'Duct surface temperature (°C)',ylabel:'Predicted ignition probability',probability:true,vlines:lines,shading:c.outside_individual_ranges,points:$('showTrials').checked?{x:d.observations.temperature_C,y:d.observations.fire}:null});
 $('trialNote').hidden=!$('showTrials').checked;
 chart('temperature-chart',t.time_s,[{name:'Temperature °C',y:t.temperature_C,color:colors.ode}],{compact:true,xhi:t.residence_time_s,ylo:Math.min(...t.temperature_C)-10,yhi:Math.max(d.conditions.surface_C,...t.temperature_C)+20,xlabel:'Time (s)',ylabel:'Parcel temperature (°C)',hlines:[{value:d.conditions.surface_C}],vlines:[{value:t.residence_time_s}]});
 chart('induction-chart',t.time_s,[{name:'Induction I',y:t.induction,color:colors.ode}],{compact:true,xhi:t.residence_time_s,ylo:0,yhi:1.08,xlabel:'Time (s)',ylabel:'Induction progress I',hlines:[{value:1}],vlines:[{value:t.residence_time_s}]});
 $('timingText').textContent=`Residence limit: ${fmt(t.residence_time_s,3)} s · ${t.ignited?'I = 1 reached at '+fmt(t.ignition_time_s,3)+' s':'I = 1 not reached before departure'}`;
 $('p50Text').textContent=`50% crossings — ODE: ${thresholdLabel(d.ode_p50)} · Logistic: ${thresholdLabel(d.logistic_p50)}`;
}
async function update(e){if(e)e.preventDefault();$('run').disabled=true;$('run').textContent='Calculating…';$('error').textContent='';try{const body=Object.fromEntries(ids.map(id=>[id,Number($(id).value)]));const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw new Error(d.error||'Prediction failed');state=d;render();}catch(e){$('error').textContent=e.message;}finally{$('run').disabled=false;$('run').innerHTML='Update comparison <span>↗</span>';}}
function download(name,content,mime){const url=URL.createObjectURL(new Blob([content],{type:mime}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('conditions').addEventListener('submit',update);$('reset').onclick=()=>{for(const id of ids)$(id).value=defaults[id];update();};$('showTrials').onchange=()=>state&&render();
$('downloadJson').onclick=()=>state&&download('ignition_prediction.json',JSON.stringify({model:metadata,prediction:state},null,2),'application/json');
$('downloadCsv').onclick=()=>{if(!state)return;const c=state.curves;const rows=['surface_temperature_C,ode_probability,logistic_probability,outside_individual_training_ranges'];c.temperature_C.forEach((t,i)=>rows.push([t,c.ode[i],c.logistic[i],c.outside_individual_ranges[i]].join(',')));download('ignition_curves.csv',rows.join('\n'),'text/csv');};
$('downloadSvg').onclick=()=>{if(!state)return;const original=$('probability-chart').querySelector('svg'),svg=original.cloneNode(true);svg.setAttribute('xmlns','http://www.w3.org/2000/svg');const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent='JP-8 stream location 5: exploratory calibrated ODE and logistic regression';svg.prepend(title);download('ignition_comparison.svg',new XMLSerializer().serializeToString(svg),'image/svg+xml');};
async function init(){try{const r=await fetch('/api/meta');if(!r.ok)throw new Error('Could not load model metadata');metadata=await r.json();$('trialCount').textContent=`${metadata.n_trials} trials · ${metadata.n_fires} fires · ${metadata.n_dates} dates`;const o=metadata.ode;const rows=[['k₁',fmt(o.k1_s_inv,4)+' s⁻¹'],['k₂,ref',fmt(o.k2_ref_s_inv,4)+' s⁻¹'],['uloc',fmt(o.local_speed_floor_m_s,4)+' m/s'],['Leff',o.length_m+' m (proxy)'],['Velocity exponent',o.velocity_exponent],['Probability a',fmt(o.probability_intercept,5)],['Probability b',fmt(o.probability_slope,5)]];$('parameterTable').innerHTML='<table>'+rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join('')+'</table>';const scores=metadata.leave_date_out_brier;$('evaluation').innerHTML='<table><tr><th>Model</th><th>Leave-date-out Brier score</th></tr>'+[['Coupled ODE + probability',scores.merged_calibrated],['Logistic regression',scores.logistic],['Training fire-rate baseline',scores.training_fire_rate]].map(r=>`<tr><td>${r[0]}</td><td>${fmt(r[1],4)}</td></tr>`).join('')+'</table>';await update();}catch(e){$('error').textContent=e.message;}}
init();

function renderBoundary(d) {
 const b=d.boundary_view,c=d.conditions;
 const curves=[
  [b.ode_i1,b.velocity_m_s,'#167b9e',''],
  [b.ode_p50,b.velocity_m_s,'#167b9e','7 5'],
  [b.logistic_p50,b.velocity_m_s,'#a54a1c','7 5'],
  [b.measured_mhsit_C,b.measured_velocity_m_s,'#277657',''],
 ];
 const values=[200,c.surface_C,...curves.flatMap(a=>a[0].filter(Number.isFinite))];
 const lo=Math.floor(Math.min(...values)/50)*50-20,hi=Math.ceil(Math.max(...values)/50)*50+20;
 const ymax=Math.max(c.velocity_m_s, ...b.velocity_m_s)*1.08;
 const X=t=>66+846*(t-lo)/(hi-lo),Y=v=>280-250*v/ymax;
 let svg='<svg viewBox="0 0 940 334" role="img" aria-label="Ignition boundaries and selected operating point">';
 for(let i=0;i<=5;i++){
  const t=lo+(hi-lo)*i/5,v=ymax*i/5;
  svg+=`<path d="M66 ${Y(v)}H912" stroke="#e5edef"/><text x="55" y="${Y(v)+4}" text-anchor="end" font-size="12">${fmt(v,1)}</text><text x="${X(t)}" y="301" text-anchor="middle" font-size="12">${fmt(t,0)}</text>`;
 }
 svg+=`<path d="M${X(b.fixed_screen_C)} 30V280" stroke="#536572" stroke-width="2" stroke-dasharray="4 4"/>`;
 for(const [ts,vs,color,dash] of curves){
  let path='',connected=false;
  ts.forEach((t,i)=>{if(!Number.isFinite(t)){connected=false;return;}path+=`${connected?'L':'M'}${X(t)} ${Y(vs[i])} `;connected=true;});
  svg+=`<path d="${path}" fill="none" stroke="${color}" stroke-width="3" stroke-dasharray="${dash}"/>`;
 }
 b.measured_mhsit_C.forEach((t,i)=>{svg+=`<circle cx="${X(t)}" cy="${Y(b.measured_velocity_m_s[i])}" r="4" fill="#277657"/>`;});
 svg+=`<rect x="${X(c.surface_C)-5}" y="${Y(c.velocity_m_s)-5}" width="10" height="10" transform="rotate(45 ${X(c.surface_C)} ${Y(c.velocity_m_s)})" fill="#24203b"/><text x="489" y="324" text-anchor="middle" font-size="13">Surface temperature (°C)</text><text transform="translate(15,155) rotate(-90)" text-anchor="middle" font-size="13">Air velocity (m/s)</text></svg>`;
 $('boundary-chart').innerHTML=svg;
 $('referenceStatus').textContent=(!b.reference_conditions_match
   ? 'No experimental reference shown: selected pressure or air temperature differs from the Table 9 nominal conditions.'
   : b.interpolated_at_operating_point_C===null
   ? 'No experimental reference at the selected speed: it is outside the Table 9 interval (0–3.35 m/s).'
   : `Interpolated Table 9 MHSIT at selected speed: ${fmt(b.interpolated_at_operating_point_C,1)} °C. The reference is descriptive and may overlap the model data source.`);
}
