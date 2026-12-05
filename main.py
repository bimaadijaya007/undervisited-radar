"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (/input/<id>.in), writes {"ranked": [...]} to /output/<id>.out.
Pure stdlib, deterministic, no network.

Method (fitted on the 12 public practice snapshots):
- per game: log-linear growth slope + residual smoothness of daily visits
  (a one-day spike that fades has a huge residual; a steady grower is smooth),
  level, favourites share and session length (staying power), age/launch rate,
  and the platform drift of established games (week type).
- ranking is the average of two gated growth-power rules, combined by
  within-snapshot rank percentile: a recent-slope rule (log level + 10 * the
  last-7-days slope) and a level-heavy rule (log level + 3 * the 14-day
  slope). Both rules only fire for smooth growers (14-day slope > 0.03 and
  residual < 0.30); everything else falls to the back. The recent-slope rule
  catches growers whose surge is too new to move the 14-day slope, the
  level-heavy rule catches near-threshold games that need little growth to
  cross 100k.
- a logistic breakout classifier over 33 features supplies probabilities;
  the list length maximises the expected nDCG-like score, using an estimate
  of the number of breakouts as the size of the truth set.
- empty list when the week's growers are all rough (median log-residual of
  growing games > 0.40): in the practice data that cleanly marks the weeks
  where nothing broke out (median residual 0.62-0.66 vs 0.17-0.22 otherwise).
"""

import json
import math
import os
import sys

LOG_W = [0.2393902681948444, -0.04669903684355769, -0.0840852298091793, -0.037076667730531726, -0.01370165419677369, 0.09531818133283744, 0.43884723765120015, 0.03886067322398564, 0.04968416376792305, -0.17461979069505743, 0.10258948966497651, 0.30384955882522197, 0.09019115234751898, 0.0014911361547160237, 0.6011268295399449, -0.013261433881676762, 0.12225062220607001, 0.1183556699372347, 0.2504741935063608, -0.08852067761120987, 0.3960308407090897, 0.05502655894110132, 0.15855552204624454, 0.1574860521212382, 0.10620138452835089, 0.1723578853258837, 0.13972106122611813, 0.379512650321254, -0.41214384427978795, 0.12551189693640918, 0.1442810302444994, 0.18686985399958253, -0.13767562557425364]
LOG_B = -4.67274733374648
LOG_MU = [4.624822707388195, 0.015230057048895945, 0.012178389409366408, 0.2744326317961627, 0.25035583440996584, 0.9483963023327842, 0.8412321157480297, 0.5176413682371919, 1.3718150537634402, 3.6516849955654798, 0.09548387096774194, 4.52725614158717, 8.06029058782559, 0.41685612563287855, 0.00017582557236858472, 0.008580158646771795, 0.0229069201155544, 0.4017447988938637, 1.0856614294305749, 0.00779127642235251, 0.09155746736071871, 0.02001390619128656, 0.10208508048183945, 0.560722037802581, 0.8522580645161282, 4.777123277877138, 4.85327356312162, 0.5000000000000001, 0.5000000000000001, 0.4999999999999998, 0.5000000000000002, 0.4999999999999997, 0.4999999999999999]
LOG_SD = [1.5022400151682886, 0.08660839919515008, 0.124085733717363, 0.2693351848619998, 0.2725990465255222, 0.5809874856885129, 0.18294656330614892, 0.27738350277807894, 0.7252476449058621, 1.480906495545965, 0.2938821215272338, 1.5987556877064353, 1.3149902098849395, 0.25558331939414314, 0.053949357447046604, 0.05115878799006791, 0.13197227803810882, 0.5179332733686323, 0.1607194362043768, 0.015093395244137265, 0.4873610333309646, 0.09842832563776133, 0.3173714952750307, 0.3119304955796498, 0.28769713815076686, 1.8518233225646, 2.1396467012635765, 0.29016899955288056, 0.2901689995528806, 0.2901689995528806, 0.29016899955288067, 0.29016899955288056, 0.29016899955288056]
NFEAT = 33
# feature order: ll7 s14 s7 r14 r7 spike decay favr sess age new launch visits
# cons smooth sf ss flat drift s2 ll7s ds dn df nz gp10 gp15
# pct_ll7 pct_s14 pct_smooth pct_favr pct_sess pct_gp10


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


def est_truth_size(probs):
    """Plug-in estimate of the number of breakouts in this snapshot.

    The median of the Poisson-binomial distribution of the breakout count
    (each game breaks out independently with its logistic probability). The
    plain expected count overstates the truth size in quiet weeks, which
    inflates the assumed score denominator and stretches lists past the
    point where their top picks stop paying off; the median tracks the
    checker's actual denominator more closely.
    """
    dist = [1.0]
    for p in probs:
        nd = [0.0] * (len(dist) + 1)
        for t, d in enumerate(dist):
            nd[t] += d * (1.0 - p)
            nd[t + 1] += d * p
        dist = nd
    acc = 0.0
    for t, d in enumerate(dist):
        acc += d
        if acc >= 0.5:
            return min(10, t)
    return min(10, len(dist) - 1)


def best_k(probs, m):
    """Pick the list length maximising the expected checker score.

    probs are the breakout probabilities in ranked order; m is the plug-in
    size of the truth set, which sets the score's denominator exactly as
    the checker computes it: weights summed over max(k, min(|T|, 10)).
    """
    wts = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_v = 0, 0.0
    for k in range(0, min(10, len(probs)) + 1):
        d = max(k, m)
        den = sum(wts[:d]) if d > 0 else 1.0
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
    for x in xs:
        z = sum(((x[j] - LOG_MU[j]) / LOG_SD[j]) * LOG_W[j]
                for j in range(NFEAT)) + LOG_B
        pl.append(1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0)

    def growth_power(r, slope_key, mult):
        # gated growth-power rule: only smooth growers score at all
        if r["s14"] > 0.03 and r["r14"] < 0.30:
            return r["ll7"] + mult * r[slope_key]
        return -99.0

    rb7 = [growth_power(r, "s7", 10.0) for r in raws]
    rb3 = [growth_power(r, "s14", 3.0) for r in raws]
    ens = [0.0] * len(ids)
    for pct in (rank_pct(rb7, ids), rank_pct(rb3, ids)):
        for i in range(len(ids)):
            ens[i] += pct[i] / 2.0
    order = sorted(range(len(ids)), key=lambda i: (-ens[i], ids[i]))
    probs = [pl[i] for i in order]
    k = best_k(probs, est_truth_size(pl))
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
