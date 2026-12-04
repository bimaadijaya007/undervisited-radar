"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (/input/<id>.in), writes {"ranked": [...]} to /output/<id>.out.
Pure stdlib, deterministic, no network.

Method (fitted on the 12 public practice snapshots):
- per game: log-linear growth slope + residual smoothness of daily visits
  (a one-day spike that fades has a huge residual; a steady grower is smooth),
  level, favourites share and session length (staying power), age/launch rate,
  and the platform drift of established games (week type).
- three rankers are averaged by within-snapshot rank percentile: a logistic
  breakout classifier, a pairwise ranker, and a growth-power rule
  (log level + 10 * slope among smooth growers).
- list length is chosen to maximise the expected nDCG-like score, using the
  expected number of breakouts as the size of the truth set.
- empty list when the week's growers are all rough (median log-residual of
  growing games > 0.40): in the practice data that cleanly marks the weeks
  where nothing broke out (median residual 0.62-0.66 vs 0.17-0.22 otherwise).
"""

import json
import math
import os
import sys

LOG_W = [0.18335259840378057, 0.04307924960452879, 0.014939719082151779, -0.04731001550081388, -0.03835305435087432, -0.03162300771252226, 0.2879962979344236, 0.07329604278184339, 0.07824700550118029, -0.14539237468921754, 0.08695649616817173, 0.21720289935982212, 0.07121606678902591, -0.006530078662002396, 0.3278308115704146, 0.030446752261358758, 0.08379722856158532, 0.0990602106141218, 0.2318753825838973, -0.029916572659064628, 0.18734858378655603, 0.08717594056042739, 0.11727782305153203, 0.15793620328061328, -0.0029630197297200035, 0.16888752577469843, 0.15488771271778362, 0.23922980960196075, -0.1206954416857104, 0.0979894753798826, 0.11071214807632666, 0.1300701361598459, 0.055679075440883935]
LOG_B = -4.584742657052821
LOG_MU = [4.624822707388195, 0.015230057048895945, 0.012178389409366408, 0.2744326317961627, 0.25035583440996584, 1.9042055230892, 0.8412321157480297, 0.5176413682371919, 1.3718150537634402, 3.6516849955654798, 0.09548387096774194, 4.52725614158717, 8.06029058782559, 0.41685612563287855, 0.00017582557236858472, 0.008580158646771795, 0.0229069201155544, 0.4017447988938637, 1.0856614294305749, 0.00779127642235251, 0.09155746736071871, 0.020013906191286554, 0.10208508048183945, 0.560722037802581, 0.8522580645161282, 4.777123277877138, 4.85327356312162, 0.5000000000000002, 0.5000000000000002, 0.4999999999999996, 0.5000000000000002, 0.4999999999999996, 0.4999999999999999]
LOG_SD = [1.5022400161672886, 0.08660840019415007, 0.124085734716363, 0.26933518586099986, 0.27259904752452224, 2.0433494275425965, 0.1829465643051489, 0.277383503777079, 0.7252476459048621, 1.480906496544965, 0.29388212252623386, 1.5987556887054353, 1.3149902108839395, 0.2555833203931432, 0.053949358446046605, 0.05115878898906791, 0.13197227903710881, 0.5179332743676323, 0.16071943720337675, 0.015093396243137264, 0.48736103432996464, 0.09842832663676132, 0.3173714962740308, 0.3119304965786498, 0.2876971391497669, 1.8518233235636, 2.1396467022625765, 0.2901690005518806, 0.29016900055188066, 0.2901690005518806, 0.2901690005518807, 0.2901690005518806, 0.2901690005518806]
RN_W = [0.3355185187133595, -0.054398954931337055, -0.06306290620641858, -0.2310804745492589, -0.12393070276652153, -0.01762469847507849, 0.24636511275440423, 0.1855225166633717, 0.003546392100388449, -0.2777635237815075, 0.24915327999656153, 0.4169525344805367, 0.12268766818855097, 0.028605032804985896, 0.36044073200373333, -0.20760885627441558, 0.08306948245286028, 0.15687427402472143, -9.093079388517195e-18, 0.11331893942843961, 0.20113408813932984, -0.02162954589406534, 0.21819443785843606, 0.17042334388976665, -0.10654794235233374, 0.24673805247724104, 0.20253729161715098, 0.42589985295735244, -0.07538617097920193, 0.3423574137437093, 0.3048840753208415, 0.1575199041006632, 0.145651765494469]
RN_MU = [4.624822707388195, 0.015230057048895945, 0.012178389409366408, 0.2744326317961627, 0.25035583440996584, 1.9042055230892, 0.8412321157480297, 0.5176413682371919, 1.3718150537634402, 3.6516849955654798, 0.09548387096774194, 4.52725614158717, 8.06029058782559, 0.41685612563287855, 0.00017582557236858472, 0.008580158646771795, 0.0229069201155544, 0.4017447988938637, 1.0856614294305749, 0.00779127642235251, 0.09155746736071871, 0.020013906191286554, 0.10208508048183945, 0.560722037802581, 0.8522580645161282, 4.777123277877138, 4.85327356312162, 0.5000000000000002, 0.5000000000000002, 0.4999999999999996, 0.5000000000000002, 0.4999999999999996, 0.4999999999999999]
RN_SD = [1.5022400161672886, 0.08660840019415007, 0.124085734716363, 0.26933518586099986, 0.27259904752452224, 2.0433494275425965, 0.1829465643051489, 0.277383503777079, 0.7252476459048621, 1.480906496544965, 0.29388212252623386, 1.5987556887054353, 1.3149902108839395, 0.2555833203931432, 0.053949358446046605, 0.05115878898906791, 0.13197227903710881, 0.5179332743676323, 0.16071943720337675, 0.015093396243137264, 0.48736103432996464, 0.09842832663676132, 0.3173714962740308, 0.3119304965786498, 0.2876971391497669, 1.8518233235636, 2.1396467022625765, 0.2901690005518806, 0.29016900055188066, 0.2901690005518806, 0.2901690005518807, 0.2901690005518806, 0.2901690005518806]
NFEAT = 33
# feature order: ll7 s14 s7 r14 r7 spike decay favr sess age new launch visits
# cons smooth sf ss flat drift s2 ll7s ds dn df nz gp10 gp15
# pct_ll7 pct_s14 pct_smooth pct_favr pct_sess pct_gp10
I_GP10 = 25
I_S14 = 1
I_R14 = 3


def slope_resid(dv):
    xs = []
    ys = []
    for i, v in enumerate(dv):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    n = len(xs)
    if n < 3:
        return 0.0, 1.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 1.0
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    res = [y - (my + s * (x - mx)) for x, y in zip(xs, ys)]
    mean = sum(res) / n
    var = sum((r - mean) ** 2 for r in res) / n
    return s, math.sqrt(var)


def median(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return 1.0
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def raw_feats(g, drift):
    dv = g.get("daily_visits") or []
    n = len(dv)
    nz = sum(1 for v in dv if v > 0)
    last3 = dv[-3:] if n >= 3 else dv
    last7 = dv[-7:] if n >= 7 else dv
    l3 = sum(last3) / len(last3) if last3 else 0.0
    l7 = sum(last7) / len(last7) if last7 else 0.0
    s7, r7 = slope_resid(last7)
    s14, r14 = slope_resid(dv)
    early = dv[:-3] if n > 3 else dv
    base = median(early) if early else 0.0
    spike = (max(last3) / base) if last3 and base > 0 else 1.0
    peak3 = max(last3) if last3 else 0
    decay = dv[-1] / peak3 if peak3 > 0 else 1.0
    visits = g.get("visits", 0) or 0
    favr = min((g.get("favorites", 0) or 0) / visits, 0.12) if visits else 0.0
    sess = min(g.get("avg_session_min", 0) or 0, 30.0)
    age = g.get("days_since_release", 1) or 1
    new = 1.0 if age <= 3 else 0.0
    launch_rate = visits / age
    cons = (min(last7) / max(last7)) if last7 and max(last7) > 0 else 0.0
    s14c = max(-0.35, min(0.35, s14))
    s7c = max(-0.35, min(0.35, s7))
    smooth = s14 * max(0.0, 1.0 - min(r14, 0.5) / 0.5)
    flat_q = math.exp(-abs(s14) * 20.0) * favr * sess
    ll7 = math.log1p(l7)
    return {
        "ll7": ll7, "s14": s14c, "s7": s7c, "r14": min(r14, 1.0),
        "r7": min(r7, 1.0), "spike": math.log1p(spike), "decay": decay,
        "favr": favr * 10.0, "sess": sess / 10.0, "age": math.log1p(age),
        "new": new, "launch": math.log1p(launch_rate),
        "visits": math.log1p(visits), "cons": cons, "smooth": smooth,
        "sf": s14 * favr * 10.0, "ss": s14 * sess / 10.0, "flat": flat_q,
        "drift": drift, "s2": s14 * s14, "ll7s": ll7 * s14c,
        "ds": drift * s14c, "dn": drift * new, "df": drift * favr * 10.0,
        "nz": nz / 14.0, "gp10": ll7 + 10.0 * s14c, "gp15": ll7 + 15.0 * s14c,
    }


KEYS = ["ll7", "s14", "s7", "r14", "r7", "spike", "decay", "favr", "sess",
        "age", "new", "launch", "visits", "cons", "smooth", "sf", "ss",
        "flat", "drift", "s2", "ll7s", "ds", "dn", "df", "nz", "gp10", "gp15"]
PCT_KEYS = ["ll7", "s14", "smooth", "favr", "sess", "gp10"]


def pct_ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
    r = [0.0] * len(vals)
    for pos, i in enumerate(order):
        r[i] = pos / max(len(vals) - 1, 1)
    return r


def rank_pct(scores, ids):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
    pct = [0.0] * len(scores)
    for pos, i in enumerate(order):
        pct[i] = 1.0 - pos / max(len(scores) - 1, 1)
    return pct


def best_k(probs, exp_t):
    n = len(probs)
    wts = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_v = 0, 0.0
    for k in range(0, min(10, n) + 1):
        m = max(k, min(int(round(exp_t)), 10))
        den = sum(wts[:m]) if m > 0 else 1.0
        val = sum(probs[i] * wts[i] for i in range(k)) / den if den else 0.0
        if val > best_v:
            best_v, best_k = val, k
    return best_k


def solve(snap):
    games = snap.get("games") or []
    est = [g for g in games if (g.get("visits", 0) or 0) >= 25000]
    first7 = sum(sum((g.get("daily_visits") or [])[:7]) for g in est)
    last7 = sum(sum((g.get("daily_visits") or [])[7:14]) for g in est)
    drift = (last7 / first7) if first7 > 0 else 1.0
    elig = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    if not elig:
        return []
    # week type: median log-residual among growing games
    grow_res = []
    for g in elig:
        s, r = slope_resid(g.get("daily_visits") or [])
        if s > 0.05:
            grow_res.append(r)
    med_res = median(grow_res)
    if med_res > 0.40:
        return []
    raws = [raw_feats(g, drift) for g in elig]
    pcts = {k: pct_ranks([r[k] for r in raws]) for k in PCT_KEYS}
    ids = [str(g.get("id")) for g in elig]
    xs = []
    for i, r in enumerate(raws):
        xs.append([r[k] for k in KEYS] +
                  [pcts["ll7"][i], pcts["s14"][i], pcts["smooth"][i],
                   pcts["favr"][i], pcts["sess"][i], pcts["gp10"][i]])
    pl = []
    rn = []
    rb = []
    for x in xs:
        z = sum(((x[j] - LOG_MU[j]) / LOG_SD[j]) * LOG_W[j]
                for j in range(NFEAT)) + LOG_B
        pl.append(1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0)
        rn.append(sum(((x[j] - RN_MU[j]) / RN_SD[j]) * RN_W[j]
                      for j in range(NFEAT)))
        rb.append(x[I_GP10] if (x[I_S14] > 0.03 and x[I_R14] < 0.30) else -99.0)
    ens = [0.0] * len(ids)
    for pct in (rank_pct(pl, ids), rank_pct(rn, ids), rank_pct(rb, ids)):
        for i in range(len(ids)):
            ens[i] += pct[i] / 3.0
    order = sorted(range(len(ids)), key=lambda i: (-ens[i], ids[i]))
    probs = [pl[i] for i in order]
    k = best_k(probs, sum(pl))
    return [ids[i] for i in order[:k]]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        if not os.path.isdir(in_dir):
            in_dir = "/input" if os.path.isdir("/input") else "."
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not ins:
            raise SystemExit("no .in file found")
        case = ins[0]
        in_path = os.path.join(in_dir, case)
        if not os.path.isdir(out_dir):
            out_dir = "/output" if os.path.isdir("/output") else "."
        out_path = os.path.join(out_dir, case[:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    ranked = solve(snap)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
