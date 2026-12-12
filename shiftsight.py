"""Synthetic defect inspection with held-out batches and auditable scoring."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

N = 48
KINDS = ("clean", "scratch", "pit", "edge notch")
BATCHES = (
    # name, brightness, lighting slope, noise, brushing, defect contrast
    ("A", 112, -18, 2.4, 3, 29), ("B", 142, 12, 3.1, 5, 27),
    ("C", 127, 23, 2.2, 6, 31), ("D", 151, -11, 4.1, 4, 26),
    ("E", 105, 7, 3.8, 7, 24), ("F", 136, -24, 3.5, 6, 23),
    ("G", 119, 30, 4.6, 8, 21), ("H", 159, -28, 5, 9, 18),
    ("I", 125, -26, 4.7, 8, 20), ("J", 147, 25, 4.0, 9, 22),
)
Y, X = np.indices((N, N))

def image(batch, kind, seed):
    _, level, slope, noise, brush, contrast = BATCHES[batch]
    r = np.random.default_rng(seed)
    material = level + slope * (X / N - .5) + r.uniform(-18, 18) * (Y / N - .5)
    material += brush * np.sin(Y * r.uniform(.6, 1.9) + r.uniform(0, 6.3))
    material += r.normal(0, noise, (N, N)) + r.uniform(-13, 13)
    background = 36 + r.normal(0, 2.5, (N, N))
    part = (X >= 5) & (X <= 42) & (Y >= 5) & (Y <= 42)
    surface = np.where(part, material, background)
    # Ordinary blemishes on every class make contrast alone an imperfect signal.
    blem = Image.new("L", (N, N))
    draw = ImageDraw.Draw(blem)
    for _ in range(r.integers(1, 5)):
        x, y = r.integers(8, 39, 2)
        draw.ellipse((x-1, y-1, x+1, y+1), fill=int(r.uniform(4, 17)))
    surface -= np.asarray(blem.filter(ImageFilter.GaussianBlur(.65)), float)
    # Shared nuisance signal, independent of label.
    mark_x = int(r.integers(10,39))
    surface[5, mark_x:mark_x+3] -= r.uniform(1, 23)
    if kind != "clean":
        overlay = Image.new("L", (N, N))
        draw = ImageDraw.Draw(overlay)
        x, y = r.integers(12, 36, 2)
        delta = int(contrast * r.uniform(.45, 1.45))
        if kind == "scratch":
            length, angle = r.uniform(6, 14), r.uniform(0, np.pi)
            dx, dy = np.cos(angle)*length/2, np.sin(angle)*length/2
            draw.line((x-dx,y-dy,x+dx,y+dy), fill=delta, width=int(r.integers(1, 3)))
            surface -= np.asarray(overlay.filter(ImageFilter.GaussianBlur(.35)), float)
        if kind == "pit":
            radius = int(r.integers(1, 4))
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=delta)
            surface -= np.asarray(overlay.filter(ImageFilter.GaussianBlur(.65)), float)
        if kind == "edge notch":
            edge = int(r.integers(4))
            w = int(r.integers(1, 5))
            points = [(x-3,5),(x,5+w),(x+3,5)]
            for _ in range(edge):
                points = [(N-1-b,a) for a,b in points]
            draw.polygon(points, fill=255)
            # Finishing can leave clean edge variation too; notch depth is not always obvious.
            frac = r.uniform(.14,.67)
            surface = np.where(np.asarray(overlay)>0, surface*(1-frac)+background*frac, surface)
    return np.clip(surface, 0, 255).astype("uint8")

# Features intentionally simple enough to audit and run verbatim in JavaScript.
def features(img):
    a = img.astype(float)
    mid = a[8:40,8:40]
    centered = a - np.median(a[:,8:40],axis=1,keepdims=True)
    m=centered[8:40,8:40]
    h = np.abs(m[:,1:] - m[:,:-1])
    v = np.abs(m[1:,:] - m[:-1,:])
    noise = max(1.0,np.median(h))
    z = ((centered[7:40,6:39]+centered[7:40,8:41]+centered[6:39,7:40]+centered[8:41,7:40])/4-centered[7:40,7:40])/noise
    edges = [a[5,8:40]-a[7,8:40], a[42,8:40]-a[40,8:40],
             a[8:40,5]-a[8:40,7], a[8:40,42]-a[8:40,40]]
    ring = np.concatenate([(edge-np.median(edge))/noise for edge in edges])
    top = lambda t,k: np.sort(t,axis=None)[-k:].mean()
    return np.array([mid.std(), (ring**2).mean(), top(h/noise,15), top(v/noise,15), top(z,4), top(z,18),
                     top(-ring,2), top(-ring,8), (z>4.0).sum(), (ring < -5.0).sum()])

def all_rows(count):
    return [(b,kind,b*100000+k*10000+i,image(b,kind,b*100000+k*10000+i))
            for b in range(len(BATCHES)) for k,kind in enumerate(KINDS) for i in range(count)]

def threshold(y, p):
    """Maximize balanced accuracy on validation only; deterministic tie choice."""
    best = (-1, 0.0)
    for t in np.unique(p):
        pred = p >= t
        tp = np.sum(y & pred); fp = np.sum(~y & pred); fn = np.sum(y & ~pred)
        tn = np.sum(~y & ~pred)
        best = max(best,(.5*(tp/max(1,tp+fn)+tn/max(1,tn+fp)),float(t)))
    return best[1]

def metrics(y, score, cut):
    tn,fp,fn,tp = map(int,confusion_matrix(y,score>=cut,labels=[False,True]).ravel())
    return dict(auc=float(roc_auc_score(y,score)),ap=float(average_precision_score(y,score)),
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tn=tn,fp=fp,fn=fn,tp=tp)

def interval(y, p):
    # Within-held-out-batch image resampling: conditional on these exact two batches.
    rng=np.random.default_rng(730)
    groups = np.split(np.arange(len(y)),2)
    draws=[]
    for _ in range(400):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        draws.append(roc_auc_score(y[ix],p[ix]))
    return [float(q) for q in np.quantile(draws,[.025,.975])]

def png(a):
    f=io.BytesIO()
    Image.fromarray(a).resize((192,192),Image.Resampling.NEAREST).save(f,format="PNG")
    return base64.b64encode(f.getvalue()).decode()

def run(out, count=100):
    rows=all_rows(count)
    a=np.array([features(row[3]) for row in rows])
    y=np.array([row[1]!="clean" for row in rows])
    b=np.array([row[0] for row in rows])
    base = a[:,0] # Standard deviation of part interior; assumes high spread means defect.
    train = b<4; val = (b>=4)&(b<6); pilot = (b>=6)&(b<8); test = b>=8
    a=a[:,1:] # Absolute interior contrast is reserved for the baseline.
    scale=StandardScaler().fit(a[train])
    model=LogisticRegression(C=1.0,max_iter=2000).fit(scale.transform(a[train]),y[train])
    p=model.predict_proba(scale.transform(a))[:,1]
    cut=threshold(y[val],p[val]); bc=threshold(y[val],base[val])
    breakdown={}
    for kind in KINDS:
        ix=np.array([r[1]==kind for r in rows])&test
        breakdown[kind]={"flagged":int(np.sum(p[ix]>=cut)),"total":int(ix.sum())}
    # Transparent gallery selection: fixed examples plus the highest scoring false positive
    # and the lowest scoring missed defect, if the model makes those errors.
    fixed=[np.flatnonzero(test & (np.array([r[1]==k for r in rows])))[0] for k in KINDS]
    fp=np.flatnonzero(test & ~y & (p>=cut)); fn=np.flatnonzero(test & y & (p<cut))
    selected=list(dict.fromkeys(fixed+([int(fp[np.argmax(p[fp])])] if len(fp) else [])+
                                ([int(fn[np.argmin(p[fn])])] if len(fn) else [])))
    gallery=[dict(batch=BATCHES[rows[i][0]][0],kind=rows[i][1],seed=rows[i][2],png=png(rows[i][3]),
                  raw=base64.b64encode(rows[i][3].tobytes()).decode(),score=float(p[i])) for i in selected]
    data=dict(model={"mean":scale.mean_.tolist(),"scale":scale.scale_.tolist(),
                    "weights":model.coef_[0].tolist(),"intercept":float(model.intercept_[0]),"threshold":cut},
              counts={"train":int(train.sum()),"validation":int(val.sum()),"test":int(test.sum())},
              report={"baseline":metrics(y[test],base[test],bc),"trained":metrics(y[test],p[test],cut),
                      "pilot_trained":metrics(y[pilot],p[pilot],cut),
                      "auc_interval_conditional":interval(y[test],p[test]),"baseline_threshold":bc,
                      "by_batch":{BATCHES[j][0]:metrics(y[b==j],p[b==j],cut) for j in (8,9)},
                      "by_kind":breakdown}, gallery=gallery)
    out.mkdir(parents=True,exist_ok=True)
    (out/"results.json").write_text(json.dumps({k:v for k,v in data.items() if k!="gallery"},indent=2)+"\n")
    template=Path(__file__).with_name("demo")/"template.html"
    (out/"ShiftSight-Demo.html").write_text(template.read_text().replace("__MODEL_DATA__",json.dumps(data,separators=(",",":"))))
    return data

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("dist"))
    args=parser.parse_args()
    d=run(args.out)
    print(json.dumps(d["report"],indent=2))
