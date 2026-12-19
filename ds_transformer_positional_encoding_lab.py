#!/usr/bin/env python3
"""Sinusoidal positional encodings from the Transformer paper, explored through similarity structure."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def positional_encoding(pos,d_model):
    enc=[]
    for i in range(d_model):
        angle=pos/(10000**(2*(i//2)/d_model))
        enc.append(math.sin(angle) if i%2==0 else math.cos(angle))
    return enc

def cosine(a,b):
    denom=math.sqrt(dot(a,a))*math.sqrt(dot(b,b)) or 1.0
    return dot(a,b)/denom

def encoding_table(seq_len,d_model):
    return [positional_encoding(p,d_model) for p in range(seq_len)]

def main():
    print("=== Transformer Positional Encoding Lab ===")
    d=16; table=encoding_table(24,d)
    print("Encoding for position 0:",fmt(table[0],2))
    print("Encoding for position 1:",fmt(table[1],2))
    print("Encoding for position 7:",fmt(table[7],2))
    print("\nCosine similarity of position 10 with neighbours:")
    for offset in (0,1,2,4,8,13):
        print(f" offset {offset:2d}: {cosine(table[10],table[10+offset]):.3f}")
    print("\nWavelength per dimension pair:")
    for i in range(0,d,2):
        wavelength=2*math.pi*(10000**(i/d))
        print(f" dims {i}-{i+1}: wavelength={wavelength:9.1f} positions")
    token=[random.gauss(0,0.5) for _ in range(d)]
    combined=[token[i]+table[3][i] for i in range(d)]
    print("\nToken embedding + position 3 encoding:",fmt(combined,2))
    diffs=[table[p+1][i]-table[p][i] for p in range(5) for i in range(2)]
    print("Nearby positions differ smoothly; far ones decorrelate.")

if __name__=="__main__":
    main()
