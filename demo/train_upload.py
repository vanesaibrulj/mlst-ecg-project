"""Build the browser forest from detector-aligned DS1 windows and score DS2."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import wfdb
from sklearn.ensemble import RandomForestClassifier
from audit import RECORDS
from build_viewer import LABELS

here = Path(__file__).resolve().parent
raw = Path(sys.argv[1])
model = here / 'forest.json'
train = '101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230'.split()
assert not set(train) & set(RECORDS) and '202' not in RECORDS
classes = 'NSVF'

def read(rid, testing):
    name = str(raw / rid)
    rec = wfdb.rdrecord(name)
    assert rec.fs == 360
    x = rec.p_signal[:,rec.sig_name.index('MLII')].astype('<f4')
    args = ['node',here/'detect.js'] + ([model] if testing else [])
    out = json.loads(subprocess.check_output(args,input=x.tobytes()))
    ann = wfdb.rdann(name,'atr')
    ref = {int(p):LABELS[s] for p,s in zip(ann.sample,ann.symbol) if s in LABELS}
    # Assign closest pairs first, with each peak used at most once.
    times = np.array(list(ref))
    pairs = []
    for p in out['peaks']:
        j = np.searchsorted(times,p)
        for t in times[max(j-1,0):j+1]:
            if abs(p-t)<=54:
                pairs.append((abs(p-t),p,int(t)))
    match, used = {}, set()
    for _,p,t in sorted(pairs):
        if p not in match and t not in used:
            match[p] = ref[t]
            used.add(t)
    if rid == '200':
        np.savetxt(here/'sample.csv',x[:21600],fmt='%.3f',header='MLII',comments='')
    return ref, out, match

X,y = [],[]
for rid in train:
    _,out,match = read(rid,False)
    for row in out['rows']:
        label = match.get(row['p'])
        if label in list(classes):
            X.append(row['f'])
            y.append(classes.index(label))
rf = RandomForestClassifier(n_estimators=48,max_depth=10,min_samples_leaf=5,
                            class_weight='balanced_subsample',random_state=42,n_jobs=2)
rf.fit(X,y)
trees = []
for estimator in rf.estimators_:
    t = estimator.tree_
    tree = []
    for i,left in enumerate(t.children_left):
        if left<0:
            v = t.value[i,0]
            tree.append((v/v.sum()).round(8).tolist())
        else:
            tree.append([int(t.feature[i]),float(t.threshold[i]),int(left),int(t.children_right[i]),0])
    trees.append(tree)
model.write_text(json.dumps(trees,separators=(',',':')))
matrix = np.zeros((5,5),int)
totals = np.zeros(3,int)
for rid in RECORDS:
    ref,out,match = read(rid,True)
    totals += [len(ref),len(out['peaks']),len(match)]
    for label in ref.values():
        if label in classes:
            matrix[classes.index(label),4]+=1
    for p,pred in out['rows']:
        label = match.get(p)
        if label=='Q':
            continue
        k = classes.index(label) if label else 4
        if label:
            matrix[k,4]-=1
        matrix[k,classes.index(pred)]+=1
print('Training rows',len(X),'reference / detected / matched',totals)
print('N S V F unmatched (rows = reference, columns = predictions)')
print(matrix)
print('End-to-end macro F1',np.mean(2*matrix.diagonal()[:4]/(matrix.sum(0)+matrix.sum(1))[:4]))
