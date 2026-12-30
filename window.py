"""Extra samples for the Letter: finite-size triangle and double-join tests.

The two adjacent choices s=k or k+1 let r=2e-s take either parity.
Columns in global_window.csv distinguish a triangle alone from the union
of this event with zero-measurement recovery. The latter is our protocol.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from math import exp, log2, prod
import argparse
import random
import experiment as ex


def run_window(job):
    k,s,e,draws,seed = job
    rng = random.Random(seed)
    r = 2*e-s
    pure = magic = triangles = reach = 0
    for _ in range(draws):
        c = ex.axis_checks(ex.sample_checks(k,s,e,rng),k)
        f, g = ex.zero_tests(c)
        tri = ex.triangle(c)
        pure += f
        magic += g
        triangles += tri
        reach += g or tri
    mean = prod(range(k-5,k+1))*64/6*2.**(-3*r)
    return (k,s,e,r,draws,pure,magic,triangles,reach,
            round(r-2*log2(k),8),round(mean,10),round(1-exp(-mean),10),seed)


def run_join(job):
    n,e,times,count,seed = job
    k, block = n//2, n//3
    start = (n-e)//2
    cut = {2*(block-1), 2*(2*block-1)}
    rng = random.Random(seed)
    gs = ex.gates()
    scores = {t:[0,0,0] for t in times}
    # Same packed rows and XOR lookup as in experiment.local_job.
    # Here we also test for a triangle on the union of the two ends.
    for _ in range(count):
        v = [a for i in range(k) for a in (3 << (2*i), 2 << (2*i), 0, 1 << (2*k+i))]
        for t in range(-4*block, times[-1]+1):
            if t in scores:
                rows = ex.eliminate_aux(v[2*start:2*(start+e)], k)
                c = ex.columns(rows,k)
                f,g = ex.zero_tests(c)
                scores[t][0] += f
                scores[t][1] += g
                scores[t][2] += (g or ex.triangle(c))
            if t == times[-1]:
                break
            for j in range(2*(t % 2),2*n-2,4):
                if t < 0 and j in cut:
                    continue
                a,b,c,d = v[j:j+4]
                ab = a^b
                cd = c^d
                lookup = (0,a,b,ab,c,c^a,c^b,c^ab,d,d^a,d^b,d^ab,cd,cd^a,cd^b,cd^ab)
                p,q,w,y = gs[rng.randrange(len(gs))]
                v[j:j+4] = (lookup[p],lookup[q],lookup[w],lookup[y])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--chains", type=int, default=2048)
    parser.add_argument("--which", choices=("all","global","local"), default="all")
    parser.add_argument("--output", type=Path, default=ex.HERE/"data")
    a = parser.parse_args()
    assert a.samples>0 and a.chains>0 and a.chains%16==0
    a.output.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.which in ("all","global"):
            jobs = []
            for k in (256,128,64,32,16):
                for x in range(6):
                    r = 2*int(log2(k))+x
                    s = k + r%2
                    jobs.append((k,s,(s+r)//2,a.samples,ex.SEED+2000000+k*50+r))
            for k in (24,48,96):
                r = {24:10, 48:12, 96:14}[k]
                jobs.append((k,k,(k+r)//2,a.samples,ex.SEED+2000000+k*50+r))
            rows = list(pool.map(run_window,jobs))
            ex.write_csv(a.output/"global_window.csv",
                         "k s e r samples exact mixed triangles constructive_one offset mean_leading poisson_finite seed",
                         rows)
            print("global window",len(rows),"settings",len(rows)*a.samples,"draws",flush=True)
        if a.which in ("all","local"):
            rows = []
            for n,e in ((48,17),(96,30),(192,55)):
                times = tuple(int(t*n/96) for t in (0,24,32,40,48,56,64,72,80,88,96,112,128,160,192))
                jobs = [(n,e,times,a.chains//16,ex.SEED+3000000+100*n+j)
                        for j in range(16)]
                res = list(pool.map(run_join,jobs))
                for t in times:
                    counts = (sum(b[t][i] for b in res) for i in range(3))
                    rows.append((n,n//2,e,2*e-n//2,t,a.chains,*counts))
                print("joining",n,a.chains,"trajectories",flush=True)
            ex.write_csv(a.output/"joining_window.csv",
                         "n k e r t samples exact mixed constructive_one",rows)


if __name__ == "__main__":
    main()

