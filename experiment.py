"""AI-assisted illustrative AquaHome simulation; not original group implementation.
Run: python experiment.py. No external dependencies; outputs cases.csv and metrics.json.
All scenarios and probabilities are deliberately synthetic, not calibrated.
"""
import csv, json, itertools
from pathlib import Path
STATES=('normal','waste','leak')
PRIOR=(.80,.15,.05)
TRANS=((.84,.13,.03),(.32,.60,.08),(.04,.04,.92))
# Flow bins: <2, 2 to <10, >=10 L/min. Context: expected activity 0/1.
# P(flow bin | state, context): rows normal,waste,leak.
EMIT={0:((.90,.09,.01),(.22,.58,.20),(.08,.65,.27)),
      1:((.12,.48,.40),(.04,.25,.71),(.08,.45,.47))}
# Known clean observation sequence, context sequence, target final state, cap profile
CASES=[
 ('N1','Quiet overnight','normal',[0,0,0],[0,0,0],[100,100,100]),
 ('N2','Scheduled shower','normal',[12,13,11],[1,1,1],[100,100,100]),
 ('N3','Laundry cycle','normal',[6,7,6],[1,1,1],[80,85,70]),
 ('N4','Legitimate high use','normal',[14,13,12],[1,1,1],[80,90,70]),
 ('N5','Intermittent use','normal',[0,12,0],[0,1,0],[70,80,65]),
 ('W1','Excess irrigation','waste',[11,15,16],[1,1,1],[80,75,70]),
 ('W2','Unscheduled tap use','waste',[4,5,0],[0,0,0],[80,75,70]),
 ('W3','Repeated heavy use','waste',[15,16,15],[1,1,1],[70,65,60]),
 ('L1','Overnight low leak','leak',[3,4,3],[0,0,0],[80,80,70]),
 ('L2','Overnight strong leak','leak',[12,13,12],[0,0,0],[80,75,60]),
 ('L3','Leak during activity','leak',[7,8,7],[1,1,1],[80,70,65]),
 ('L4','Persistent unplanned flow','leak',[5,5,5],[0,0,0],[70,70,65]),
 ('L5','Very small leak','leak',[1,1,1],[0,0,0],[80,75,70]),
 ('N6','Capacity constrained normal use','normal',[0,0,0],[0,0,0],[45,45,35]),
]
def dbn(readings, contexts):
    p=list(PRIOR)
    for t,(f,c) in enumerate(zip(readings,contexts)):
        if t: p=[sum(p[i]*TRANS[i][j] for i in range(3)) for j in range(3)]
        if f is not None:
            b=0 if f<2 else 1 if f<10 else 2
            likelihood=[EMIT[c][i][b] if c is not None else (EMIT[0][i][b]+EMIT[1][i][b])/2 for i in range(3)]
            p=[x*y for x,y in zip(p,likelihood)]
            p=[x/sum(p) for x in p]
    # Leak alerts use a fixed posterior decision threshold.
    label='leak' if p[2]>=.50 else ('waste' if p[1]>=.50 else 'normal')
    return label,p

def baseline(readings):
    observed=[x for x in readings if x is not None]
    return 'leak' if observed and observed[-1]>=10 else 'normal'

def advice(label):
    return {'normal':'Continue monitoring','waste':'Review avoidable use; choose eco mode','leak':'Inspect fixtures and confirm leak; request isolation if safe'}[label]

# Essential demand is already reserved; remaining capacity is the input cap.
# All chores mandatory. Each tuple (period, liters, mode) delivers its specified service.
OPTIONS=(tuple((t,l,m) for t in (0,1) for l,m in ((60,'standard'),(45,'eco'))),
         ((1,50,'day'),(2,35,'evening')))
def feasible(plan,cap):
    return len(plan)==len(OPTIONS) and all(sum(x[1] for x in plan if x[0]==t)<=cap[t] for t in range(3))
def greedy(cap):
    plan=[]
    for opts in OPTIONS:
        for choice in opts:
            if sum(x[1] for x in plan if x[0]==choice[0])+choice[1]<=cap[choice[0]]:
                plan.append(choice);break
        else: return None
    return plan

def optimize(cap):
    plans=[p for p in itertools.product(*OPTIONS) if feasible(p,cap)]
    return min(plans,key=lambda p:(sum(x[1] for x in p),sum(x[0] for x in p))) if plans else None

def degraded(f,c,i):
    # Same case label, missing middle reading + unknown context, deterministic last-reading error.
    offsets=(4,-4,0)
    return [f[0],None,max(0,f[2]+offsets[i%3])],[c[0],None,None]

def metrics(rows):
    n=len(rows); tp=sum(r['truth']=='leak' and r['prediction']=='leak' for r in rows); fp=sum(r['truth']!='leak' and r['prediction']=='leak' for r in rows); fn=sum(r['truth']=='leak' and r['prediction']!='leak' for r in rows); tn=n-tp-fp-fn
    plans=[r for r in rows if r['feasible']]; flagged=[r for r in rows if r['prediction']!='normal']
    return dict(n=n,tp=tp,fp=fp,fn=fn,tn=tn,accuracy=(tp+tn)/n,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),three_class_accuracy=sum(r['truth']==r['prediction'] for r in rows)/n,feasible=len(plans),flagged=len(flagged),advised=sum(bool(r['advice']) for r in flagged),liters=sum(r['liters'] for r in plans),mean_liters=sum(r['liters'] for r in plans)/len(plans) if plans else None)

def main():
    rows=[]
    for i,(cid,name,truth,f,c,cap) in enumerate(CASES):
        for setting in ('clean','difficult'):
            obs,ctx=(f,c) if setting=='clean' else degraded(f,c,i)
            for agent in ('threshold','dbn'):
                pred,p=dbn(obs,ctx) if agent=='dbn' else (baseline(obs),None)
                plan=optimize(cap) if agent=='dbn' else greedy(cap)
                rows.append(dict(case=cid,description=name,setting=setting,agent=agent,truth=truth,readings=obs,context=ctx,capacity=cap,prediction=pred,p_leak=round(p[2],6) if p else '',advice=advice(pred),feasible=plan is not None,liters=sum(x[1] for x in plan) if plan else '',plan=plan))
    result={f'{a}_{s}':metrics([r for r in rows if r['agent']==a and r['setting']==s]) for a in ('threshold','dbn') for s in ('clean','difficult')}
    # Pairwise comparison excludes infeasible plans; not actual household savings.
    pairs=[(greedy(x[5]),optimize(x[5])) for x in CASES]; matched=[(a,b) for a,b in pairs if a is not None and b is not None]
    base=sum(sum(x[1] for x in a) for a,b in matched); opt=sum(sum(x[1] for x in b) for a,b in matched)
    result['matched_plans']=dict(n=len(matched),baseline_liters=base,optimized_liters=opt,estimated_reduction=(base-opt)/base)
    out=Path(__file__).resolve().parent
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
