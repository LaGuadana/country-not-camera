"""Check far-away test_shared trips (>=500 km from any training image of that photographer): are errors the
photographer's usual country, or are these trips in countries the photographer never shot in training?
  python scripts/far_trips_check.py
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
from place_vs_camera import nearest_train_km
man=pd.read_csv("data/c32/manifest.csv",dtype=str,keep_default_na=False)
dist=nearest_train_km(man)
tr=man[man.split=="train"]
modal=tr.groupby("creator_id").country.agg(lambda s:s.value_counts().index[0])
ctry_sets=tr.groupby("creator_id").country.agg(set)
for run in ["runs/ft_imagenet","runs/ft_imagenet_s1","runs/scratch_s1"]:
    p=pd.read_csv(f"{run}/eval/predictions.csv",dtype=str,keep_default_na=False)
    q=p[p.split=="test_shared"].copy(); q["km"]=q.id.map(dist)
    q["modal"]=q.creator_id.map(modal); q["incountry"]=[c in ctry_sets.get(k,set()) for k,c in zip(q.creator_id,q.country)]
    for lab,b in [("<25",q[q.km<25]),(">=500",q[q.km>=500])]:
        err=b[b.pred!=b.country]
        print(run,lab,"n",len(b),"true country not in photographer's train countries %.0f%%"%(100*(~b.incountry).mean()),
              "errors=photographer modal country %.0f%%"%(100*(err.pred==err.modal).mean()),
              "acc %.1f"%(100*(b.pred==b.country).mean()),
              "acc when true country in photographer's train set %.1f"%(100*(b[b.incountry].pred==b[b.incountry].country).mean()))
