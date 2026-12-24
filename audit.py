from collections import Counter
import re
import numpy as np,pandas as pd
from intel import dates
TOPICS={'gaming':'gaming|games?|gameplay|xbox|playstation|nintendo|fortnite|minecraft|pokemon|zelda|overwatch|mario|roblox|esports|ps4|fps|console|gamer|headset','technology':'tech|technology|laptop|smartphone|android|iphone|camera|headphones|keyboard|processor|tablet|pc|unboxing|gadget|speaker','food':'cooking|cook|kitchen|recipe|food|baking|bake|chicken|breakfast|pasta|snack|chef|meal','fitness':'fitness|gym|workout|squats|training|exercise|cardio|running|marathon|yoga','beauty':'makeup|beauty|skincare|sunscreen|cosmetics|lipstick|foundation|moisturizer'}
AVOID={'adult':'porn|nsfw|explicit sex|xxx','violence':'gore|violent|brutal kill|execution','medical claims':'miracle cure|cures|heals cancer','extreme dieting':'starvation diet|crash diet|thinspo'}
def hits(t,pat):return t.str.contains(r'\b(?:'+pat+r')\b',case=False,regex=True)
def tokens(t):return Counter(re.findall(r'\b[a-z]{3,}\b',' '.join(t).lower()))
def cosine(a,b):return sum(v*b[k] for k,v in a.items())/max(1,(sum(v*v for v in a.values())*sum(v*v for v in b.values()))**.5)
def signals(g):
    g=g.sort_values(['date','post']);v=g.views.to_numpy(float);d=dates(g)
    if len(g)<12:return dict(jump=1,gap=1,shift=0,risk=0)
    e=np.searchsorted(d,d-7,side='right');i=np.flatnonzero(e>=10);ratios=np.ones(len(v))
    if len(i):
        windows=np.lib.stride_tricks.sliding_window_view(v,10)
        ratios[i]=(v[i]+1)/(np.median(windows[e[i]-10],axis=1)+1)
    jump=max(1,np.minimum(ratios[1:],ratios[:-1]).max())
    gaps=np.diff(d);gap=gaps.max()/max(3,np.percentile(gaps,80))
    shift=1-cosine(tokens(g.title.iloc[-35:-5]),tokens(g.title.iloc[-5:]))
    prior=[1-cosine(tokens(g.title.iloc[i-25:i]),tokens(g.title.iloc[i:i+5])) for i in range(max(25,len(g)-60),len(g)-9,5)]
    excess=max(0,shift-np.median(prior)) if prior else 0
    return dict(jump=float(jump),gap=float(gap),shift=float(excess),risk=float(max(np.log1p(jump)/4,np.log1p(gap)/3,2*excess)))
