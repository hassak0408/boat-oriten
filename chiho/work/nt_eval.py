# NN3 と T3 の答え合わせ（検証計画 NN3・T3。結果を見る前に置いた）。今の形＝5場は木 V1＋昔の分も学ぶ NN（NNo）、外の場は木 V6b＋NN。本番の作り・値は期間の外で決める。5場は騎手のずれの直し（KZ5）まで掛けてくらべる
# 段1（NN3）：NN を、(イ) 名前も覚える NN に替える、(ロ) 2つの平均、(ハ) 2つとも掛ける。3着内も NN3 の1着の見込みから作った物。段2（T3）：段1で通った形（無ければ今の形）の3着内の元の木だけを、3着内用の重みで学んだ木に替える（NN3 の2つ目の出口も使う形は数字だけ）
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1, t3_eval as T
def load():
    D=N1.D
    for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo']),('nk_t3_pred',['p3_V1e','p3_V6e']),('nk_nn3_pred',[f'p{k}_{n}' for n in ('NAn','NAo') for k in ('1','3')]+['p3_NAn2','p3_NAo2'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
    return T.jkey(D)
if __name__=='__main__':
    D=load(); print('年ごとの頭',D.groupby('年').size().to_dict())
    for nm,sel,t2,v,e,a,b in (('5場',D['まとまり']=='5',True,'V1','V1e','NNo','NAo'),('外の場',D['まとまり']!='5',False,'V6b','V6e','NN','NAn')):
        s=E.Set(D[sel]); hm=['h_V1','mg_V1']; fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o); pr=lambda *x:[f'p{k}_{y}' for y in x for k in '13']
        for k in '13': s.D[f'p{k}_av']=(s.D[f'p{k}_{a}']+s.D[f'p{k}_{b}'])/2
        f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]
        def more(t,o,z): d=s.L3(o[1])-s.L3(z[1]); print(f'  {t} 年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
        now=fin(N1.cross(s,pr(v)+hm+pr(a),t2)); C={'イ':pr(b),'ロ':pr('av'),'ハ':pr(a,b)}; O={}; ok={}
        for k,c in C.items(): O[k]=fin(N1.cross(s,pr(v)+hm+c,t2,k)); ok[k]=s.cmp(f'【決めごと NN3】{nm}：({k}) と 今',O[k],now); more(k,O[k],now)
        w={k:max(s.ci(s.L3(O[k][1])-s.L3(now[1]),p)[0] for p in 'AB') for k in O if ok[k]}; g=min(w,key=w.get) if w else ''; print(f'  {nm} 段1で選ぶ形：',g or '今のまま',w)
        base=O[g] if g else now; nn=C[g] if g else pr(a); q=f'p3_{b}2'      # 段2：3着内の元だけ替える（NN は NN3 の2つ目の出口。段1が通らなければ、木だけ）
        def t3(tree,net):
            c=list(nn)
            if net: c=[q if x==f'p3_{b}' else x for x in c]
            if g=='ロ' and net: s.D['p3_av2']=(s.D[f'p3_{a}']+s.D[q])/2; c=['p1_av','p3_av2']
            return fin(N1.cross(s,[f'p1_{v}',f'p3_{e}' if tree else f'p3_{v}']+hm+c,t2,'木だけ3着内用' if tree and not net else ''))
        full=t3(True,False); s.cmp(f'【決めごと T3】{nm}：3着内の元の木を3着内用の重みの物に替える と 段1の形',full,base); more('T3',full,base)
        if g: s.cmp(f'{nm}：木と、NN3 の2つ目の出口の両方に替える と 段1の形（数字だけ）',t3(True,True),base); s.cmp(f'{nm}：NN3 の2つ目の出口だけに替える と 段1の形（数字だけ）',t3(False,True),base)
        s.cmp(f'{nm}：全部入れた形 と 今（数字だけ）',full,now)
        if t2: z=fin(N1.cross(s,pr('V1')+hm+pr('NN'),t2)); s.cmp(f'{nm}：全部入れた形 と 1/2 の朝の本番（NN1 入り。数字だけ）',full,z)
        else: z=fin(N1.cross(s,pr('V1')+hm+pr('NN'),t2)); s.cmp(f'{nm}：全部入れた形 と 1/2 の朝の本番（NN1 入り。数字だけ）',full,z)
