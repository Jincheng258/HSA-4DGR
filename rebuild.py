"""Optional, Python 3.9+. Regenerate the table sources from the CSV files in this directory."""
from pathlib import Path
import csv, json
from statistics import mean
out=Path(__file__).resolve().parent
ev=out
def data(n):
 with (ev/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def standard(r):
 return {**r,**{k:float(r[k]) for k in ('psnr','ssim','lpips_vgg')},'bytes':int(r['bytes']),'frames':int(r['frames'])}
def avg(v):
 return {**{k:mean(i[k] for i in v) for k in ('psnr','ssim','lpips_vgg')},**{k:sum(i[k] for i in v) for k in ('bytes','frames')}}
methods=['SAGA-L','FP16','T55']
ds=['DyNeRF','GI','Technicolor']
by={(r['scene'],r['method']):standard(r) for r in data('scenes.csv')}
R={v['scene']:v for v in data('bitstream.csv')}
sc={d:sorted(k for k,v in R.items() if v['dataset']==d) for d in ds}
assert len(R)==16 and len(by)==48
main={d:{m:avg([by[k,m] for k in sc[d]]) for m in methods} for d in ds}
ctrl={v['method']:standard(v) for v in data('Controls_summary.csv')}
crops={k:by[k,'T55'] for k in R}
size={d:{f:sum(int(R[k][f]) for k in sc[d]) for f in 'gauss fine feature network other mask spacing container'.split()} for d in ds}
for d in ds:assert sum(size[d].values())==main[d]['T55']['bytes']

from shutil import copyfile
import re
td=out/'tables'; td.mkdir(exist_ok=True)
ev=out;ev.mkdir(exist_ok=True)
files=[]
def wr(name,s): (out/name).write_text(s.strip()+'\n',encoding='ascii')
def row(*a): return ' & '.join(map(str,a))+r' \\'+'\n'
def mc(n,s,al='c'):return r'\multicolumn{'+str(n)+'}{'+al+'}{'+s+'}'
def cm(i,j):return r'\cmidrule(lr){%s-%s}'%(i,j)
def bf(z):return r'\textbf{'+z+'}'
def tab(spec,header,rr,w=r'\linewidth',sp='3.5',stretch='1.18'):
 return r'{\setlength{\tabcolsep}{'+sp+r'pt}\renewcommand{\arraystretch}{'+stretch+r'}'+('\n'+r'\resizebox{'+w+r'}{!}{%' if w else '')+'\n'+r'\begin{tabular}{@{}'+spec+r'@{}}\toprule'+'\n'+header+r'\midrule'+'\n'+rr+r'\bottomrule'+'\n'+r'\end{tabular}'+('}' if w else '')+'}\n'
def section(s,n):return row(mc(n,r'\colorbox[gray]{0.93}{\strut '+bf(s)+r'\hspace{15pt}}','@{}l'))
def block(tag,s,h,main,note=''):
 files.append((tag,s))
 wr('tables/'+s+'.tex',r"""% Requires booktabs, graphicx and xcolor.
\begin{table*}[!htbp]
\centering\small
\definecolor{hsafirst}{HTML}{FFC5C2}
\definecolor{hsasecond}{HTML}{FFDBB3}
\definecolor{hsathird}{HTML}{FFF0AD}
\setlength{\fboxsep}{1.15pt}
\caption{"""+h+r'}\label{tab:hsa-'+s+'}\n'+main+(r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+note+r'\end{minipage}' if note else '')+'\n'+r'\end{table*}')
def score(x,stack,desc=True,dec=4):
 v=round(float(x),dec);q=sorted(set(round(float(a),dec) for a in stack),reverse=desc).index(v)
 ns=f'{float(x):.{dec}f}'
 return (r'\colorbox{hsa'+['first','second','third'][q]+'}{'+ns+'}') if q<3 else ns
def linehead(s):return r'\par\smallskip\noindent\textbf{'+s+r'}\par\smallskip'+'\n'
op=['FP16','T55','SAGA-L']
lab={'FP16':'Grouped FP16','T55':bf('HSA-4DGR'),'SAGA-L':'SAGA-L'}
labels={'DyNeRF':'DyNeRF','GI':'Google Immersive','Technicolor':'Technicolor'}
features=['psnr','ssim','lpips_vgg','bytes']
up,down=r'$\uparrow$',r'$\downarrow$'
col=['PSNR'+up,'SSIM'+up,'LPIPS'+down,'MB'+down]
def cells(z,m,pp=3,sp=4,lp=4,mb=3):
 return [score(z[m][f]/(1e6 if f=='bytes' else 1),[v[f]/(1e6 if f=='bytes' else 1) for v in z.values()],f in features[:2],d) for f,d in zip(features,[pp,sp,lp,mb])]
def group(names,sets,order=op,compact=False):
 n=len(sets)
 h=row('Method',*[mc(4,bf(j)) for j in names])+''.join(cm(2+4*i,5+4*i) for i in range(n))+'\n'+row('',*col*n)
 z=''.join(row(lab[m],*[q for v in sets for q in cells(v,m,3,4,4)]) for m in order)
 return tab('l'+'rrrr'*n,h,z,sp='2.3' if n>3 else '3.25',stretch='1.24' if compact else '1.32')
total={m:avg([by[k,m] for k in R]) for m in methods}
assert all([sorted(methods,key=lambda m:-z[m]['psnr'])==op for z in [*main.values(),total]])
nt=r'We average quality equally over scenes and sum actual packet bytes ($1$ MB $=10^6$ bytes). PSNR is in dB. LPIPS uses VGG. Red, orange and yellow mark the best three distinct displayed values in each column. Equal values share a color. GI denotes Google Immersive. HSA-4DGR uses T55.'
block('1','main',r'\textbf{Novel view synthesis.} Held-out views of 16 scenes at three measured operating points.',group(['DyNeRF (6)','GI (5)','Technicolor (5)','All scenes (16)'],[*main.values(),total]),nt)
z=''
def delta(x,d):return '$'+f'{x:+.{d}f}'+'$'
for a in ['FP16','SAGA-L']:
 z+=section('Reference model, '+lab[a],8)
 for key,u in zip(ds+['All'],[*main.values(),total]):
  v,w=u[a],u['T55'];diff=(w['bytes']-v['bytes'])/1e6
  z+=row(key,f"{v['bytes']/1e6:.3f}",f"{w['bytes']/1e6:.3f}",delta(diff,3),delta(100*(w['bytes']/v['bytes']-1),2)+r'\%',*[delta(w[f]-v[f],d) for f,d in zip(features,[4,6,6])])
block('2','compression',r'\textbf{Compression and reconstruction quality.} Differences are HSA-4DGR minus the indicated reference.',tab('lrrrrrrr',row('Dataset','Ref. MB','Ours MB',r'$\Delta$MB','Size change',r'$\Delta$PSNR',r'$\Delta$SSIM',r'$\Delta$LPIPS'),z,sp='8.3',stretch='1.16',w=r'.9\linewidth'),r'Grouped FP16 and HSA-4DGR share the trained parent. SAGA-L uses separate rate-constrained training. A negative size change means fewer bytes. These comparisons use individual operating points with unequal bitstreams.')
ks=['gauss','fine','feature','network','other','mask','spacing','container']
fields=['Gaussian offsets','Fine offsets','Coarse features','Network weights','Structure and metadata','Tier IDs','Anchor spacing','Container']
sz=size['DyNeRF']; sm=sum(sz.values())
left=tab('lrr',row('Field','MB',r'Share (\%)'),''.join(row(q,f'{sz[k]/1e6:.4f}',f'{100*sz[k]/sm:.2f}') for k,q in zip(ks,fields))+r'\midrule'+'\n'+row(bf('Total'),f'{sm/1e6:.4f}','100.00'),sp='6.35')
right=tab('lrrr',row('Tier',r'Share (\%)','XYZ','Time'),row('Low','36','8','9')+row('Middle','30','9','10')+row('High','34','10','11'),sp='8.4')
z=''
for m,q,rank in [('E','FP16','---'),('P0L','FP16','---'),('U','9 / 10','---'),('H55','Tiered','Geometry'),('T55','Tiered','Combined')]:
 v=ctrl[m]; z+=row(bf(m) if m=='T55' else m,('No' if m=='E' else 'Yes'),q,rank,*cells(ctrl,m,5,6,6,4),*[score(v[k],[r[k] for r in ctrl.values()],k=='dynamic_psnr',d) for k,d in [('dynamic_psnr',4),('temporal_change_mae_dynamic',6)]])
bottom=tab('llllrrrrrr',row('Variant','TOSP','XYZ / time','Rank',*col,'Dyn. PSNR'+up,'Temp. MAE'+down),z)
def mp(w,cap,t):return r'\begin{minipage}[t]{'+w+r'\linewidth}\centering\textbf{'+cap+r'}\par\smallskip'+'\n'+t+r'\end{minipage}'
block('3','ablation',r'\textbf{DyNeRF ablations.} All five variants use the same high-fidelity parent and the same six scenes.',mp('.466','(a) T55 bitstream',left)+r'\hfill'+mp('.48','(b) Bits per component',right+r'\par\smallskip\footnotesize XYZ gives bits per spatial coordinate. Each tier assigns one additional bit to time. OAHO ranks surviving slots using 85\% rendering contribution and 15\% geometry. H55 uses geometry alone. The two variants differ only in ranking.')+linehead('(c) Slot pruning and precision allocation')+bottom,r'E and P0L use the same LZMA format. E inherits the FP16 scores after tensor and image checks. P0L omits low-opacity slots. U uses 9 spatial bits and 10 time bits. Dynamic PSNR and temporal MAE refer to moving pixels.')
z=section('Multi-view video',3)+row('DyNeRF','6 scenes, 1,800 frames',r'$1352\times1014$, camera 00, 300 frames per scene')+row('Google Immersive','5 scenes, 1,350 frames',r'$1280\times960$, camera 0001, 150 or 300 frames')+row('Technicolor','5 scenes, 1,291 frames',r'$1024\times544$, camera 00, 191 to 300 frames')+section('Representations and coding',3)+row('SAGA-L','Reference model',r'Large configuration, training rate weight $\lambda=0.004$')+row('Grouped FP16','Shared parent','Offsets grouped by parent anchor, mixed floating-point storage')+row('HSA-4DGR','T55 deployment','Opacity pruning and contribution-guided bit allocation')+row('LZMA','Lossless coding','Per-field archive members with a CRC integrity check')+section('Evaluation',3)+row('Full images','PSNR, SSIM, LPIPS','One held-out view per scene, LPIPS with the VGG backbone')+row('Motion regions','PSNR, temporal MAE','Consecutive reference frames define the moving pixels')+row('Bitstreams','File length in bytes','Payload, model data, side information and container overhead')
block('B.1','assets',r'\textbf{Datasets, models and measurements.} Each method uses the same held-out frames within a scene.',tab('lll',row('Asset','Scope','Use in this study'),z,stretch='1.28'),r'GI uses the Exhibit segment of Alexa and 150 frames for Goats. Birthday contributes 191 frames and Fabien contributes 200. SAGA-L sizes use lossless archives of the native representation. Scores use the native model with verified equivalent tensors or a direct evaluation of the archived model.')
z=''
for label,rr in [
 ('Representation and optimization',[
 ('Optimization schedule','30,000 steps per scene, seed 0'),
 ('Fine anchors','180,000 anchors, 10 Gaussian slots per anchor'),
 ('Slot coordinates',r'Spatial offsets $(\Delta x,\Delta y,\Delta z)$ and temporal offset $\Delta t$'),
 ('High-fidelity parent','Training codec and learnable mask disabled'),
 ('GI Flames','Geometry and MLP learning rate multipliers ramp from 0.1 to 1 in 800 steps')]),
 ('Temporal opacity upper-bound pruning (TOSP)',[
 ('Candidate slots','1,800,000 per scene before pruning'),
 ('Opacity bound',r'$U_i=\max_{t\in\mathcal{T}}\alpha_i\exp[-(t-\tau_i)^2/(2\sigma_i^2)]$ over target frames'),
 ('Retention rule',r'Keep the offset if $U_i\geq0.0037$')]),
 ('Occlusion-aware hierarchical quantization (OAHO)',[
 ('Training samples','Three times and four cameras per scene'),
 ('Pixel contribution',r'$T_i(p)\alpha_i(p)$, summed over pixels and normalized by image area'),
 ('Contribution score','Maximum across sampled views and times'),
 ('Slot ranking',r'$0.85\,r_{\mathrm{contribution}}+0.15\,r_{\mathrm{geometry}}$'),
 ('Low / middle / high tiers',r'36\%, 30\% and 34\% of retained slots'),
 ('Component precision','8, 9 and 10 bits per spatial axis, with one extra bit for time')]),
 ('Packet layout and measurements',[
 ('Auxiliary precision','12-bit fine offsets, 9-bit coarse features, 10-bit log spacing'),
 ('Offset blocks','128 slots per block with separate steps for each axis'),
 ('Bitstream','Tier IDs, quantized codes, scales, anchor data and network parameters'),
 ('CPU measurement','Intel Xeon Gold 6530, in-memory LZMA extraction including CRC checks'),
 ('Timing protocol','One warm-up and five timed reads per scene, then mean of scene medians')])]:
 z+=section(label,2)+''.join(row(*a) for a in rr)
block('C.2','settings',r'\textbf{Model and training settings.} The encoder applies both TOSP and OAHO after training.',tab('ll',row('Parameter','Setting'),z,sp='5',stretch='1.2'),r'The timing protocol measures individual archive fields. It excludes file I/O, dequantization, model construction and rendering.')
def pane(d,keys,summary=True):
 return group([crops[k]['name'] for k in keys]+([d+' overall'] if summary else []),[{m:by[k,m] for m in methods} for k in keys]+([main[d]] if summary else []),compact=True)
z=''
for i,d in enumerate(ds):
 a=sc[d];z+=linehead('('+chr(97+i)+') '+labels[d])+pane(d,a[:3],False)+r'\par\medskip'+'\n'+pane(d,a[3:])
block('D.3','scenes',r'\textbf{Per-scene reconstruction quality and actual bitstreams.} Each pair of panels covers a dataset. The rightmost group in the second panel summarizes all its scenes.',z,nt+r' The SAGA-L entry for Horse includes the completed 300-frame recovery run.')
z=''
choices={'DyNeRF':['coffee_martini','flame_salmon_1'],'GI':['02_Flames','06_Goats'],'Technicolor':['Painter','Train']}
for i,d in enumerate(ds):
 a=choices[d]
 z+=linehead('('+chr(97+i)+') '+labels[d])+group([crops[k]['name'] for k in a]+['Two-scene mean / total'],[{m:by[k,m] for m in methods} for k in a]+[{m:avg([by[k,m] for k in a]) for m in methods}],compact=True)
z+=linehead('(d) Motion regions across all scenes')
temp=data('Temporal_summary.csv')
z2=''
for d in ds:
 a=[r for r in temp if r['dataset']==d]
 for v in a:
  z2+=row(d,lab[v['method']],v['pairs'],*[score(v[k],[r[k] for r in a],k=='dynamic_psnr',n) for k,n in [('dynamic_psnr',5),('temporal_change_mae_dynamic',7)]])
 if d!=ds[-1]:z2+=r'\addlinespace'+'\n'
z+=tab('llrrr',row('Dataset','Model','Frame pairs','Dynamic PSNR'+up,'Temporal MAE'+down),z2,w=r'.86\linewidth',sp='7')
block('D.4','motion',r'\textbf{Challenging sequences and motion regions.} Panels (a)--(c) use full images of selected scenes. Panel (d) uses moving pixels across the complete datasets.',z,r'The motion mask thresholds the maximum absolute RGB change between consecutive ground-truth frames at $12/255$, followed by $5\times5$ dilation. Temporal MAE measures error in predicted frame differences inside that mask. The first frame of each scene has no preceding frame. The paired motion analysis covers the parent and its compressed variant.')
src=r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=17mm,top=16mm,bottom=19mm]{geometry}
\usepackage{booktabs,graphicx}
\usepackage{xcolor}
\setlength{\parindent}{0pt}
\setlength{\abovecaptionskip}{3pt}
\setlength{\belowcaptionskip}{6pt}
\setlength{\floatsep}{14pt}
\setlength{\textfloatsep}{12pt}
\setlength{\intextsep}{12pt}
\begin{document}
"""
for tag,name in files:
 if tag in ['B.1','D.3','D.4']:src+=r'\clearpage'+'\n'
 if '.' in tag:src+=r'\renewcommand{\thetable}{'+tag[0]+r'.\arabic{table}}'+'\n'
 if tag=='B.1':src+=r'\setcounter{table}{0}'+'\n'
 src+=r'\input{tables/'+name+'.tex}\n'
wr('main.tex',src+r'\end{document}')
print(files,total)

full=(out/'main.tex').read_text(encoding='ascii')
for v in td.glob('*.tex'):full=full.replace(r'\input{tables/'+v.name+'}',v.read_text(encoding='ascii'))
(out/'standalone.tex').write_text(full,encoding='ascii')

