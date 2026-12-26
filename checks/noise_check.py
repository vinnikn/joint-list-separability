# Noise check on DEVELOPMENT data only: dates outside every study window, pairs that are never allied pairs.
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import sys, glob, itertools, warnings, time, pandas as pd, numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
warnings.filterwarnings('ignore')
root = sys.argv[1]
df = pd.read_csv(glob.glob(root + '/dataset/posts/AllPosts201811_202003.csv/*')[0], low_memory=False)
df['dt'] = pd.to_datetime(df['Date'], format='%b %d, %Y @ %H:%M:%S.%f')
df['txt'] = df['Data'].fillna('').astype(str)
t = df[(df.txt.str.strip()!='') & (df.txt!='No Text')].copy()
t = t[~t.duplicated('txt', keep=False)]
t = t[t.txt.str.split().str.len()>=5]
OFF = [('2019-04-08','2019-06-10'),('2019-09-13','2019-11-29')]
LISTMATES = [{'Benny Gantz','Yair Lapid',"Moshe Bogie Ya'alon",'Gabi Ashkenazi'},
 {'Ayelet Shaked','Naftali Bennett','Rafi Peretz','Bezazel Smotrich','Itamar Ben-Gvir'},
 {'Amir Peretz','Orly Levy-Abkasis','Itzik Shmuli','Merav Michaeli','Nitzan Horowitz','Tamar Zandberg','Ehud Barak','Stav Shaffir','Avi Gabbay','Tzipi Livni'},
 {'Benjamin Netanyahu','Miri Regev','Moshe kahalon'}]
def mates(a,b): return any(a in s and b in s for s in LISTMATES)
def acc(xa, xb, n, seed):
    r = np.random.default_rng(seed)
    A = r.choice(xa, n, replace=False); B = r.choice(xb, n, replace=False)
    X = list(A)+list(B); y = [0]*n+[1]*n
    pipe = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), sublinear_tf=True, min_df=2), LogisticRegression(C=10, solver='liblinear'))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_score(pipe, X, y, cv=cv, scoring='accuracy').mean()
def job(lo,a,b,xa,xb,n):
    s = [acc(xa,xb,n,k) for k in range(10)]
    return dict(win=lo, pair=f'{a} | {b}', n=n, mean=np.mean(s), sd=np.std(s))
jobs=[]
for lo,hi in OFF:
    w = t[(t.dt>=lo)&(t.dt<hi)]
    cnt = w.groupby('PageName').size()
    pages = cnt[cnt>=40].index.tolist()
    pairs = [(a,b) for a,b in itertools.combinations(pages,2) if not mates(a,b)]
    print(lo,hi,'pages>=40:',len(pages),'non-listmate pairs:',len(pairs), flush=True)
    for a,b in pairs:
        xa = w[w.PageName==a].txt.values; xb = w[w.PageName==b].txt.values
        for n in (15,25,40): jobs.append((lo,a,b,xa,xb,n))
t0=time.time(); job(*jobs[0]); print('one job s:', round(time.time()-t0,2), 'jobs:', len(jobs), flush=True)
r = pd.DataFrame(Parallel(n_jobs=8)(delayed(job)(*j) for j in jobs))
print(r.groupby('n').agg(pair_windows=('mean','size'), mean_acc=('mean','mean'), min_acc=('mean','min'), max_acc=('mean','max'), sd_one_subsample=('sd','mean'), sd_between_pairs=('mean','std')).round(3).to_string())
