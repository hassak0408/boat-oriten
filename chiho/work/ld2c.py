# LD2c（検証計画）：その場で初めて走る馬の3着内の元を変える（新しい形）。あとの直しは期間の外で決める
import sys, numpy as np
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
A=E.A0; g=A.groupby(E.K); A=A[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(A['n']>=5)&(g['馬番'].transform('size')==A['n'])&A[R.COL].notna().all(axis=1).groupby([A[k] for k in E.K]).transform('all')]; P0=R.parts
def parts(mode):
    def f(s,p1,p3,h,mg):
        l1,lh,mm,lm=P0(s,p1,p3,h,mg)
        if mode=='今': return l1,lh,mm,lm
        q=s.n3(p3); hh=s.n3(h); z=(s.D['五場走数'].to_numpy()==0); return l1,lh,mm,np.log(s.n3(np.where(z,q if mode=='イ' else np.sqrt(q*hh),q)))
    return f
for nm,sel,t2 in (('5場',A['まとまり']=='5',True),('外の場',A['まとまり']!='5',False)):
    s=E.Set(A[sel]); c=[s.D[x].to_numpy(float) for x in R.COL]; n=len(s.D); O={}
    for md in ('今','イ','ロ'):
        R.parts=parts(md); p=np.empty(n); q=np.empty(n)
        for tr,te in (('A','B'),('B','A')): x,y,_=R.run(s,c,s.per==tr,None,t2); k=s.per==te; p[k]=x[k]; q[k]=y[k]
        O[md]=(p,q)
    z=(s.D['五場走数'].to_numpy()==0); hit=np.bincount(s.G,z)[s.G]>0; t=E.Set(s.D[hit]); print('####',nm,'初めての馬のいるレース',t.N,'初めての馬',int(z.sum()))
    for md in ('イ','ロ'): t.cmp(f'{nm} 案{md} と 今（初めての馬のいるレース）',(O[md][0][hit],O[md][1][hit]),(O['今'][0][hit],O['今'][1][hit]))
    for md in ('今','イ','ロ'): print('  ',md,'初めての馬の3着内 見込み→実際',[f"{pr} {O[md][1][z&(s.per==pr)].mean()*100:.1f}→{s.y3[z&(s.per==pr)].mean()*100:.1f}%" for pr in 'AB'],'当て分け',[round(float(-(s.y3[k]*np.log(O[md][1][k])+(1-s.y3[k])*np.log(1-O[md][1][k])).mean()),5) for k in (z&(s.per=='A'),z&(s.per=='B'))])
