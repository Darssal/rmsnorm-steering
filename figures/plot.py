"""Generate the analytic phase diagram and the two primary-dose plots."""
from pathlib import Path
import argparse
from collections import defaultdict
import csv
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
CELLS = [("smol","sst"),("smol","news"),("qwen","sst"),("qwen","news")]
MODEL = {"smol":"SmolLM2-135M","qwen":"Qwen2.5-0.5B"}
TASK = {"sst":"SST-2","news":"AG News"}
PHASES = [("decrease","Decline"),("dip","Dip"),("peak","Overshoot"),("increase","Gain")]
FINITE = np.array([0,.05,.25,.75,1.5,3.])
NAVY, ORANGE, INK, GRID = '#246784','#AD501D','#172831','#dce3e5'


def load(path):
    records = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row['text_sha256']
            t = float(row['t'])
            assert t not in records[key], (path,key,t)
            records[key][t] = row
    assert len(records) == 128
    rows = [records[k] for k in sorted(records)]
    for r in rows:
        assert set(r)==set(FINITE) | {-.001,.001}
        assert len({(s["phase"],s["label"]) for s in r.values()})==1
    phases = [r[0]['phase'] for r in rows]
    counts = {p:phases.count(p) for p,_ in PHASES}
    assert sum(counts.values())==len(rows)
    slopes = np.array([(float(r[.001]['logit_gap'])-float(r[-.001]['logit_gap']))/.002 for r in rows])
    resolved = abs(slopes)>1e-3
    local_neg = sum(float(r[0]['b'])*(1+float(r[0]['q']))<float(r[0]['a'])*float(r[0]['u'])
                    for r in rows)
    assert local_neg == counts['decrease'] + counts['dip']
    labels = np.array([int(r[0]['label']) for r in rows])
    assert np.array_equal(np.bincount(labels),[64,64])
    deltas = {}
    for outcome in ['local','logit_gap']:
        m = np.array([[float(r[t][outcome]) for t in FINITE] for r in rows])
        deltas[outcome] = m - m[:,[0]]
    return dict(ids=set(records), n=len(rows), counts=counts, local_neg=local_neg,
                terminal_neg=int(np.sum(slopes[resolved]<0)), resolved=int(np.sum(resolved)),
                labels=labels,deltas=deltas)


def wilson(count,n):
    z=NormalDist().inv_cdf(.975)
    p=count/n
    mid=p+.5*z*z/n
    rad=z*np.sqrt(p*(1-p)/n+.25*z*z/n**2)
    div=1+z*z/n
    return max(0.,(mid-rad)/div), min(1.,(mid+rad)/div)



# All plots use the same measurements and dose grid as the source tables.
import sys
sys.path.insert(0,str(HERE.parent))
from geometry import run_geometry as geom
WIDTH = 119/25.4
BLUE = '#145D80'
RUST = '#903B16'
def save(fig,target,num):
    fig.savefig(target/f'Fig{num}.pdf',dpi=660,facecolor='white',
                metadata={'Creator':'Matplotlib / figures/plot.py','CreationDate':None,'ModDate':None})
    plt.close(fig)

def phases(target):
    fig=plt.figure(figsize=(WIDTH,4.83))
    circle=fig.add_axes([.033,.565,.430,.392])
    sphere=fig.add_axes([.536,.565,.430,.392])
    ax=fig.add_axes([.136,.186,.831,.306])
    letters=['a','b','c']
    for x,y,title in [(.036,.956,'a   Steering plane'),(.546,.956,'b   Unit sphere'),(.036,.517,'c   Local readout')]:
        fig.text(x,y,title,size=9,weight='bold')
    geom.COLORS=('#96354B','#9A500D','#285D9D','#106755')
    reps=(0,180,100,-110)
    geom.draw_circle(circle,60,reps)
    geom.draw_sphere(sphere,60)
    # Numerals identify regions independently of colour.
    for j,(x,y) in enumerate([(.69,.105),(-.69,.105),(-.12,.70),(-.19,-.70)]):
        circle.text(x,y,['I','II','III','IV'][j],ha='center',va='center',size=8,weight='bold')
    for lab,x,y in [('I',.90,.03),('II',-.925,-.03),('III',-.10,.42),('IV',-.1,-.73)]:
        sphere.text(x,y,lab,ha='center',va='center',size=8,weight='bold',color='white',
                    bbox=dict(boxstyle='round,pad=.10',fc='#1b2936',ec='none'))
    c,v=geom.vector_pair(60)
    ts=np.linspace(0,4,601)
    ax.axhline(.5,color='#566370',lw=.75,linestyle=(0,(2,2)))
    
    for j,ang in enumerate(reps):
        x=geom.unit_plane(np.deg2rad(ang))
        A,B=geom.slopes(x,60)
        assert geom.label_phase(A,B)==j
        xs=x+ts[:,None]*v
        scores=xs@c/np.linalg.norm(xs,axis=1)
        ax.plot(ts,scores,color=geom.COLORS[j],lw=1.45,ls=['-','--','-.',(0,(1.3,1.15))][j],
                label=['I  Decline','II  Dip','III  Overshoot','IV  Gain'][j])
        if j in (1,2):
            t=-A/B
            h=x+t*v
            ax.plot(t,h@c/np.linalg.norm(h),marker='o',ms=3.7,mec=geom.COLORS[j],mfc='white',mew=1,zorder=5)
    ax.set(xlim=(0,4),ylim=(-1.16,1.16),yticks=[-1,-.5,0,.5,1],
           xlabel=r'Relative dose  $t=\alpha/\|h\|$',ylabel=r'Score  $f(t)$')
    ax.grid(axis='y',color=GRID,lw=.55)
    ax.set_axisbelow(True)
    fig.legend(loc='lower center',bbox_to_anchor=(.5,.006),frameon=False,ncol=4,
               handlelength=2.1,handletextpad=.45,columnspacing=1.3,fontsize=8)
    save(fig,target,1)

def coverage(data,target):
    fig=plt.figure(figsize=(WIDTH,2.43))
    ph=fig.add_axes([.21,.216,.348,.526])
    eff=fig.add_axes([.60,.216,.38,.526])
    ph.set(xlim=(-.5,3.5),ylim=(3.5,-.5)); ph.axis('off')
    fig.text(.012,.919,'a   Local phases',size=9,weight='bold')
    fig.text(.578,.919,'b   Initial declines',size=9,weight='bold')
    for j,title in enumerate(['I','II','III','IV']):
        ph.text(j,-.83,title,ha='center',va='center',weight='bold')
    rates=[]
    for i,cell in enumerate(CELLS):
        m,task=cell
        r=data[cell]
        ph.text(-.62,i,f'{MODEL[m]}\n{TASK[task]}',ha='right',va='center',size=8,linespacing=1.04)
        for j,(phase,_) in enumerate(PHASES):
            val=r['counts'][phase]
            fill='#d2e5e7' if val>=64 else ('#e3edee' if val else '#f1f4f5')
            ph.add_patch(Rectangle((j-.48,i-.46),.96,.92,facecolor=fill,edgecolor='none'))
            ph.text(j,i,str(val),ha='center',va='center',weight='bold' if val else 'normal',
                    color=INK if val else '#51636B',size=8.5)
            rates.append((m,task,phase,val,r['n'],*wilson(val,r['n'])))
        for lab,count,total,color,shape,offset in [
            ('local negative',r['local_neg'],r['n'],BLUE,'s',-.16),
            ('terminal negative',r['terminal_neg'],r['resolved'],RUST,'o',.16)]:
            p=count/total
            lo,hi=wilson(count,total)
            y=i+offset
            eff.errorbar(100*p,y,xerr=[[100*(p-lo)],[100*(hi-p)]],fmt=shape,
                         color=color,ms=3.9,capsize=1.65,elinewidth=.95,clip_on=False)
            if lab=='terminal negative':
                eff.text(100*hi+2.5,y,f'{count}',ha='left',va='center',color=color)
            rates.append((m,task,lab,count,total,lo,hi))
    with (target/'phase_rates.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','task','event','count','denominator','wilson95_lo','wilson95_hi'])
        w.writerows(rates)
    eff.set(ylim=(3.5,-.5),xlim=(-.6,101),xticks=[0,25,50,75,100],yticks=[])
    eff.spines['left'].set_visible(False)
    eff.grid(axis='x',color=GRID,linewidth=.6);eff.set_axisbelow(True)
    eff.tick_params(length=0,pad=3)
    handles=[Line2D([],[],marker=mk,color=color,ls='none',markersize=4.3,label=lab)
             for mk,color,lab in [('s',BLUE,'Local'),('o',RUST,'Terminal')]]
    eff.legend(handles=handles,loc='lower left',bbox_to_anchor=(-.08,1.015),ncol=2,frameon=False,
               borderaxespad=0,handletextpad=.15,handlelength=1.1,columnspacing=.75,fontsize=8)
    fig.text(.355,.04,'Documents per phase',ha='center')
    fig.text(.795,.04,'Documents (%)',ha='center')
    save(fig,target,2)

def response(data,target):
    fig,axs=plt.subplots(2,4,figsize=(WIDTH,3.46),sharex=True,sharey='row')
    fig.subplots_adjust(left=.145,right=.986,bottom=.254,top=.834,hspace=.33,wspace=.14)
    stats=[]
    for j,(m,task) in enumerate(CELLS):
        cell=data[m,task]
        # Common document resamples across doses/outcomes preserve within-document dependence.
        # Model families share the held-out items for a given task.
        rng=np.random.default_rng(18341)
        idx=np.concatenate([rng.choice(np.where(cell['labels']==k)[0],size=(2000,64)) for k in [0,1]],axis=1)
        for i,(o,col) in enumerate([('local',NAVY),('logit_gap',ORANGE)]):
            ax=axs[i,j]
            delta=cell['deltas'][o]
            q25,med,q75=np.quantile(delta,[.25,.5,.75],axis=0)
            lo,hi=np.quantile(np.median(delta[idx],axis=1),[.025,.975],axis=0)
            for t,low,middle,high,lb,ub in zip(FINITE,q25,med,q75,lo,hi):
                stats.append((m,task,o,t,len(delta),low,middle,high,lb,ub))
            ax.axhline(0,color='#89979e',linewidth=.7,linestyle='--',zorder=1)
            ax.fill_between(FINITE,q25,q75,color=col,alpha=.17,lw=0,zorder=2)
            ax.plot(FINITE,med,'-o',color=col,ms=3,lw=1.3,zorder=3)
            ax.vlines(FINITE,lo,hi,color=INK,lw=.9,zorder=4)
            for bound in (lo,hi): ax.plot(FINITE,bound,ls='none',marker='_',ms=3.5,mew=.8,color=INK,zorder=4)
            ax.set_xscale('symlog',linthresh=.05,linscale=.85,base=10)
            ax.set_xlim(-.007,4.9);ax.set_xticks([0,.05,.25,3],['0','.05','.25','3'])
            ax.tick_params(length=2,pad=2); ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y',color=GRID,lw=.65);ax.set_axisbelow(True)
            if i==0:
                ax.set_title('abcd'[j]+'  '+('Smol' if m=='smol' else 'Qwen')+'\n'+TASK[task],ha='center',fontsize=8.2,weight='bold',pad=6)
            if j==0:
                ax.set_ylabel('Local change' if i==0 else 'Margin change',labelpad=3)
    axs[0,0].yaxis.set_major_locator(MaxNLocator(3))
    axs[1,0].yaxis.set_major_locator(MaxNLocator(4,integer=True))
    fig.text(.56,.117,'Relative dose  $t$',ha='center',fontsize=8)
    handles=[Line2D([],[],color=INK,marker='o',markersize=3,label='Median'),
             Patch(fc='#d6e1e2',ec='none',label='Middle 50%'),
             Line2D([],[],color=INK,marker='|',ls='none',markersize=7,label='95% CI for median')]
    fig.legend(handles=handles,loc='lower center',ncol=3,bbox_to_anchor=(.51,.003),
               frameon=False,fontsize=8,columnspacing=1.1,handlelength=1.8)
    with (target/"dose_summary.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(['model','task','score','t','n','q25','median','q75','median_ci_lo','median_ci_hi'])
        w.writerows(stats)
    save(fig,target,3)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,default=HERE.parent/'models'/'results')
    ap.add_argument('--output',type=Path,default=HERE)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data={(m,t):load(args.results/m/t/'rows.csv') for m,t in CELLS}
    assert all(data['smol',t]['ids']==data['qwen',t]['ids'] for t in TASK)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.edgecolor':'#93a3a8','axes.linewidth':.65,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'legend.fontsize':8})
    phases(args.output)
    coverage(data,args.output)
    response(data,args.output)


if __name__=='__main__':
    main()
