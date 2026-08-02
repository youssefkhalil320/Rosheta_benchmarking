#!/usr/bin/env python3
"""
WasfaBench evaluator (v2) — per-case scoring, two denominator modes,
paired prescription-level bootstrap.

    python evaluate.py --gold gold.json --pred predictions.json [--registry registry.json]

KEY FIX vs v1: scoring is done independently per prescription and aggregated
into two modes with SEPARATE, honest denominators:

  * all_cases   : every gold prescription is scored. If the model's output is
                  missing or empty, its prediction is an empty list -> all that
                  case's gold medications are omissions. Denominator = ALL gold.
                  This is the fair, deployment number. Sorted leaderboard uses it.

  * answered    : prescriptions with no valid, non-empty output are DROPPED
                  entirely (gold + pred). Denominator = only answered cases.
                  This is "how good is the model when it works".

Never is answered-recall multiplied by validity. The two modes never share a
denominator.

Outputs per model under ./detailed_eval/<model>/ :
    report.md, results.json, substitutions.jsonl, unmatched.jsonl
Top level:
    LEADERBOARD.md   all-case F1 with bootstrap CI + adjacent-rank paired tests
"""
from __future__ import annotations
import argparse, json, os, re, sys, unicodedata, collections
from functools import lru_cache

import numpy as np
from tqdm import tqdm
from rapidfuzz.distance import Indel
from rapidfuzz import process
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------- config ----
FIELDS = ["dose", "dosage_instructions", "route_of_administration",
          "dosage_form", "frequency", "duration", "special_instructions"]
EVIDENCE_FIELDS = ["dose", "dosage_form", "frequency",
                   "route_of_administration", "duration"]
CONTINUOUS_FIELDS = {"duration", "special_instructions"}
TAU_NAME, TAU_FIELD, TAU_REAL = 0.55, 0.60, 0.72
MISSING_TOKENS = {"", "not provided", "missing", "none", "null", "n/a",
                  "na", "nil", "-", "--"}
_ARABIC_INDIC = {}
for i, c in enumerate("٠١٢٣٤٥٦٧٨٩"): _ARABIC_INDIC[ord(c)] = ord("0") + i
for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹"): _ARABIC_INDIC[ord(c)] = ord("0") + i
_INVISIBLE = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u00a0"), " ")
STRENGTH_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|iu|%)\b")
FORM_TOKENS = {"tab","tabs","tablet","tablets","cap","caps","capsule","capsules",
               "syr","syrup","susp","suspension","amp","ampoule","vial","inj",
               "injection","cream","oint","ointment","drops","sachet","supp","fc"}

# ------------------------------------------------------ canonicalization ----
@lru_cache(maxsize=200_000)
def canon_score(s):
    if s is None: return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = s.translate(_INVISIBLE).translate(_ARABIC_INDIC)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.casefold()
    s = re.sub(r"[^\w\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return "" if s in MISSING_TOKENS else s

@lru_cache(maxsize=200_000)
def canon_align(s):
    s = re.sub(r"\([^)]*\)", " ", str(s or ""))
    s = canon_score(s)
    s = STRENGTH_RE.sub(" ", s)
    toks = [t for t in s.split() if t not in FORM_TOKENS and not t.isdigit()]
    return " ".join(toks).strip()

def is_missing(s): return canon_score(s) == ""

@lru_cache(maxsize=500_000)
def name_sim(a, b):
    a, b = canon_align(a), canon_align(b)
    if not a or not b: return 0.0
    return Indel.normalized_similarity(a, b)

def chrf(hyp, ref, n=6, beta=2.0):
    hyp, ref = canon_score(hyp), canon_score(ref)
    if not hyp and not ref: return 1.0
    if not hyp or not ref: return 0.0
    def grams(s, k): return collections.Counter(s[i:i+k] for i in range(len(s)-k+1))
    tp=tp_h=tp_r=0; used=0
    for k in range(1, n+1):
        gh, gr = grams(hyp,k), grams(ref,k)
        if not gh or not gr: continue
        used+=1; inter=sum((gh&gr).values())
        tp+=inter; tp_h+=sum(gh.values()); tp_r+=sum(gr.values())
    if used==0 or tp_h==0 or tp_r==0: return 1.0 if hyp==ref else 0.0
    p,r=tp/tp_h,tp/tp_r
    if p+r==0: return 0.0
    b2=beta*beta
    return (1+b2)*p*r/(b2*p+r)

# --------------------------------------------------------------- join key ---
def case_key(filename):
    s = os.path.basename(str(filename or "")).lower()
    s = re.sub(r"\.(jpg|jpeg|png|webp|tif|tiff|bmp)$", "", s)
    mid, mph = re.search(r"(id\d+)", s), re.search(r"(photo_\d+_\d+)", s)
    if mid and mph: return f"{mph.group(1)}_{mid.group(1)}"
    if mid: return mid.group(1)
    return re.sub(r"_corrected.*$", "", s)

# ------------------------------------------------------- three-pass match ---
def _hungarian(gi, pi, fn, tau):
    if not gi or not pi: return []
    M = np.array([[fn(g,p) for p in pi] for g in gi], dtype=float)
    r,c = linear_sum_assignment(-M)
    return [(gi[i], pi[j]) for i,j in zip(r,c) if M[i,j] >= tau]

def _field_sim(g, p):
    hits=total=0.0; total=0
    for f in EVIDENCE_FIELDS:
        gv,pv=g.get(f),p.get(f)
        if is_missing(gv) or is_missing(pv): continue
        total+=1
        if canon_score(gv)==canon_score(pv): hits+=1.0
        elif name_sim(gv,pv)>=0.8: hits+=0.5
    return hits/total if total>=2 else 0.0

def match_case(gold, pred):
    exact,subs_o,subs_f=[],[],[]
    g_open,p_open=set(range(len(gold))),set(range(len(pred)))
    buckets={}
    for j in p_open: buckets.setdefault(canon_score(pred[j].get("medication_name")),[]).append(j)
    for i in sorted(g_open):
        key=canon_score(gold[i].get("medication_name"))
        if not key: continue
        b=buckets.get(key)
        while b:
            j=b.pop(0)
            if j in p_open: exact.append((i,j)); g_open.discard(i); p_open.discard(j); break
    gi,pi=sorted(g_open),sorted(p_open)
    for i,j in _hungarian(gi,pi,lambda a,b:name_sim(gold[a].get("medication_name"),
                                                    pred[b].get("medication_name")),TAU_NAME):
        subs_o.append((i,j)); g_open.discard(i); p_open.discard(j)
    gi,pi=sorted(g_open),sorted(p_open)
    for i,j in _hungarian(gi,pi,lambda a,b:_field_sim(gold[a],pred[b]),TAU_FIELD):
        subs_f.append((i,j)); g_open.discard(i); p_open.discard(j)
    return {"exact":exact,"subs_o":subs_o,"subs_f":subs_f,
            "omissions":sorted(g_open),"insertions":sorted(p_open)}

# ---------------------------------------------------------------- registry --
class Registry:
    def __init__(self, path=None):
        self.map={}; self.brands=[]
        if path and os.path.exists(path):
            raw=json.load(open(path,encoding="utf-8"))
            for k,v in raw.items():
                ck=canon_score(k)
                self.map[ck]={"actives":set(canon_score(a) for a in v.get("actives",[]) if canon_score(a)),
                              "classes":set(canon_score(c) for c in v.get("classes",[]) if canon_score(c))}
            self.brands=list(self.map.keys())
    def __bool__(self): return bool(self.map)
    def entry(self,name): return self.map.get(canon_score(name))
    @lru_cache(maxsize=100_000)
    def best_match(self,name):
        q=canon_align(name)
        if not q or not self.brands: return None,0.0
        m=process.extractOne(q,self.brands,scorer=Indel.normalized_similarity)
        return (m[0],m[1]) if m else (None,0.0)

def _script(s):
    ar=any("\u0600"<=c<="\u06ff" for c in s); la=any("a"<=c.lower()<="z" for c in s)
    return "mixed" if ar and la else "ar" if ar else "la" if la else "?"

def classify_sub(g,p,reg,via_field):
    gs,ps=canon_score(g),canon_score(p); sim=name_sim(gs,ps)
    if _script(gs)!=_script(ps) and sim>=0.45: return "transliteration"
    ge,pe=(reg.entry(gs),reg.entry(ps)) if reg else (None,None)
    if ge and pe and ge["actives"] and pe["actives"]:
        ga,pa=ge["actives"],pe["actives"]
        if ga==pa: return "same_ingredient_set"
        if ga&pa: return "composition_mismatch"
        if ge["classes"]&pe["classes"]: return "wrong_drug_same_class"
        return "wrong_drug_diff_class"
    if sim>=0.8: return "misspelling"
    if via_field or sim<0.4: return "unreadable_output"
    return "registry_unresolved" if reg else "no_registry"

def triage_ins(p,reg):
    if not reg: return "no_registry"
    if reg.entry(p): return "registry_resolvable_unmatched"
    _,s=reg.best_match(canon_score(p))
    return "probable_misspelling" if s>=TAU_REAL else "registry_unresolved_string"

# ============================================================ per-case ======
def score_case(gold, pred):
    """Score one prescription. Returns identification counts + per-field counts
    + substitution/insertion detail. `pred` is [] for invalid/empty output."""
    m=match_case(gold,pred)
    tp=len(m["exact"]); sub=len(m["subs_o"])+len(m["subs_f"])
    om,ins=len(m["omissions"]),len(m["insertions"])
    aligned=[(i,j,False) for i,j in m["exact"]]+\
            [(i,j,False) for i,j in m["subs_o"]]+\
            [(i,j,True)  for i,j in m["subs_f"]]
    # field counters: deploy (includes omitted-med gold fields as missing)
    #                  cond   (only fields inside aligned pairs)
    fc={f:{"correct":0,"wrong":0,"missing":0,"spurious":0,
           "gold_dep":0,"gold_cond":0,"pred":0,"chrf":0.0,"chrfn":0} for f in FIELDS}
    for i in m["omissions"]:
        for f in FIELDS:
            if not is_missing(gold[i].get(f)):
                fc[f]["missing"]+=1; fc[f]["gold_dep"]+=1
    med_full=0
    for i,j,_ in aligned:
        gm,pm=gold[i],pred[j]
        name_ok=canon_score(gm.get("medication_name"))==canon_score(pm.get("medication_name"))
        all_ok=name_ok
        for f in FIELDS:
            gv,pv=gm.get(f),pm.get(f); gmiss,pmiss=is_missing(gv),is_missing(pv)
            if not gmiss: fc[f]["gold_dep"]+=1; fc[f]["gold_cond"]+=1
            if not pmiss: fc[f]["pred"]+=1
            if gmiss and pmiss: continue
            if not gmiss and pmiss: fc[f]["missing"]+=1; all_ok=False
            elif gmiss and not pmiss: fc[f]["spurious"]+=1; all_ok=False
            else:
                if canon_score(gv)==canon_score(pv): fc[f]["correct"]+=1
                else: fc[f]["wrong"]+=1; all_ok=False
                if f in CONTINUOUS_FIELDS: fc[f]["chrf"]+=chrf(pv,gv); fc[f]["chrfn"]+=1
        if (i,j) in m["exact"] and all_ok: med_full+=1
    return {"tp":tp,"sub":sub,"om":om,"ins":ins,"aligned":aligned,
            "match":m,"fc":fc,"med_full":med_full}

# ------------------------------------------------------------ aggregation ---
def prf(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0.0
    r=tp/(tp+fn) if tp+fn else 0.0
    f=2*p*r/(p+r) if p+r else 0.0
    return p,r,f

def agg_ident(vecs):
    a=np.array(vecs,dtype=float)  # (N,3) tp,fp,fn
    TP,FP,FN=a.sum(axis=0)
    p,r,f=prf(TP,FP,FN)
    return {"tp":int(TP),"fp":int(FP),"fn":int(FN),
            "precision":p,"recall":r,"f1":f}

def boot_f1(vecs,B,idx):
    a=np.array(vecs,dtype=float)
    if len(a)==0: return (0.0,0.0),[]
    out=np.empty(B)
    for b in range(B):
        s=a[idx[b]].sum(axis=0); _,_,f=prf(*s); out[b]=f
    return (float(np.percentile(out,2.5)),float(np.percentile(out,97.5))),out

# ================================================================ main =======
def safe(m): return re.sub(r"[^\w.\-]+","__",str(m)).strip("_")

def load_gold(path):
    idx={}; dup=0
    for row in json.load(open(path,encoding="utf-8")):
        k=case_key(row.get("image_filename") or row.get("case_id"))
        if k in idx: dup+=1; continue
        idx[k]=row
    if dup: print(f"  [warn] {dup} duplicate gold keys ignored.")
    return idx

def load_preds(paths):
    by={}
    for path in paths:
        for row in json.load(open(path,encoding="utf-8")):
            mdl=row.get("model") or row.get("response_model") or "unknown"
            by.setdefault(mdl,{})[case_key(row.get("image_filename") or row.get("case_id"))]=row
    return by

def is_answered(rec, empty_ok):
    if rec is None: return False
    meds=rec.get("medications")
    if not isinstance(meds,list): return False
    return True if empty_ok else len(meds)>0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gold",required=True)
    ap.add_argument("--pred",required=True,help="one or more comma-separated files")
    ap.add_argument("--out",default="detailed_eval")
    ap.add_argument("--registry",default=None)
    ap.add_argument("--bootstrap",type=int,default=1000)
    ap.add_argument("--empty-is-answered",action="store_true",
                    help="treat empty-list output as a valid 'no meds' answer "
                         "(default: empty = technical failure)")
    args=ap.parse_args()

    gold_index=load_gold(args.gold)
    gold_keys=sorted(gold_index)              # fixed order for paired bootstrap
    kpos={k:i for i,k in enumerate(gold_keys)}
    N=len(gold_keys)
    print(f"{N} gold cases.")
    by_model=load_preds(args.pred.split(","))
    print(f"{len(by_model)} model(s).")
    reg=Registry(args.registry)
    print(f"Registry: {len(reg.map)} brands" if reg else "Registry: none")

    first=next(iter(by_model.values()))
    inter=len(set(gold_index)&set(first))
    print(f"Join check (first model): {inter}/{N} overlap "
          f"({100*inter/max(N,1):.1f}%).")
    if inter==0:
        print("  [ERROR] no join overlap. gold:",gold_keys[:3],"pred:",list(first)[:3]); sys.exit(1)

    # shared bootstrap indices for ALL-CASES paired comparison
    rng=np.random.default_rng(0)
    idx=rng.integers(0,N,size=(args.bootstrap,N))

    os.makedirs(args.out,exist_ok=True)
    allcase_vec_by_model={}   # model -> (N,3) aligned to gold_keys
    summary=[]

    for model,preds in by_model.items():
        # per-case vectors aligned to gold_keys (all-cases mode)
        ident_all=np.zeros((N,3))     # tp,fp,fn
        answered_mask=np.zeros(N,bool)
        ans_vecs=[]                   # answered-only identification vectors
        # field accumulators (both denominators), global + per-case recall (deploy)
        fagg={f:collections.Counter() for f in FIELDS}
        frec_case={f:np.zeros((N,2)) for f in FIELDS}  # correct_dep, gold_dep
        tax=collections.Counter(); ins_tax=collections.Counter()
        sub_recs=[]; unm_recs=[]
        med_full=med_total=rx_full=0
        gold_meds_ans=pred_meds_ans=0
        parsed=empty=0

        for k in tqdm(gold_keys,desc=safe(model),leave=False):
            gcase=gold_index[k]; gold=gcase["medications"]
            med_total+=len(gold)
            rec=preds.get(k)
            answered=is_answered(rec,args.empty_is_answered)
            if rec is not None: parsed+=1
            if rec is not None and isinstance(rec.get("medications"),list) and len(rec["medications"])==0:
                empty+=1
            pred = rec["medications"] if answered else []
            sc=score_case(gold,pred)
            tp,sub,om,ins=sc["tp"],sc["sub"],sc["om"],sc["ins"]
            fn,fp=sub+om,sub+ins
            p=kpos[k]
            ident_all[p]=[tp,fp,fn]
            if answered:
                answered_mask[p]=True
                ans_vecs.append([tp,fp,fn])
                gold_meds_ans+=len(gold); pred_meds_ans+=len(pred)
            # fields (both modes handled by which cases we later include;
            #   here we accumulate ALL cases for deploy, and mark answered)
            for f in FIELDS:
                c=sc["fc"][f]
                for kk in ("correct","wrong","missing","spurious","gold_dep","gold_cond","pred","chrf","chrfn"):
                    fagg[f][kk]+=c[kk]
                frec_case[f][p]=[c["correct"],c["gold_dep"]]
            # taxonomy / triage (all-cases; these are error catalogs)
            m=sc["match"]
            for i,j in m["subs_o"]+m["subs_f"]:
                via=(i,j) in m["subs_f"]
                gn=gold[i].get("medication_name"); pn=pred[j].get("medication_name")
                t=classify_sub(gn,pn,reg,via); tax[t]+=1
                sub_recs.append({"case":k,"gold_name":gn,"pred_name":pn,"tag":t,
                                 "name_sim":round(name_sim(gn,pn),3),"via_field":via})
            for j in m["insertions"]:
                pn=pred[j].get("medication_name"); t=triage_ins(pn,reg); ins_tax[t]+=1
                unm_recs.append({"case":k,"type":"insertion","pred_name":pn,"triage":t})
            for i in m["omissions"]:
                unm_recs.append({"case":k,"type":"omission","gold_name":gold[i].get("medication_name")})
            med_full+=sc["med_full"]
            if sc["med_full"]==len(gold) and len(gold)>0: rx_full+=1

        allcase_vec_by_model[model]=ident_all

        # ---- identification, both modes ----
        id_all=agg_ident(ident_all)
        ci_all,_=boot_f1(ident_all,args.bootstrap,idx)
        id_all["f1_ci95"]=ci_all
        id_ans=agg_ident(ans_vecs) if ans_vecs else {"tp":0,"fp":0,"fn":0,"precision":0,"recall":0,"f1":0}
        # answered-only bootstrap over its own case set
        if ans_vecs:
            na=len(ans_vecs); ia=rng.integers(0,na,size=(args.bootstrap,na))
            ci_ans,_=boot_f1(ans_vecs,args.bootstrap,ia); id_ans["f1_ci95"]=ci_ans
        else: id_ans["f1_ci95"]=(0.0,0.0)

        # ---- fields ----
        field_summary={}
        for f in FIELDS:
            c=fagg[f]
            gold_dep=c["correct"]+c["wrong"]+c["missing"]
            gold_cond=c["gold_cond"]
            pred_present=c["correct"]+c["wrong"]+c["spurious"]
            rec_dep=c["correct"]/gold_dep if gold_dep else 0.0
            rec_cond=c["correct"]/gold_cond if gold_cond else 0.0
            prec=c["correct"]/pred_present if pred_present else 0.0
            f1=2*prec*rec_dep/(prec+rec_dep) if prec+rec_dep else 0.0
            cc=frec_case[f]
            rb=np.empty(args.bootstrap)
            for b in range(args.bootstrap):
                s=cc[idx[b]].sum(axis=0); rb[b]=s[0]/s[1] if s[1] else 0.0
            field_summary[f]={"correct":c["correct"],"wrong":c["wrong"],
                "missing":c["missing"],"spurious":c["spurious"],
                "gold_present_deploy":gold_dep,"gold_present_conditional":gold_cond,
                "recall_deploy":rec_dep,"recall_conditional":rec_cond,
                "precision":prec,"f1_deploy":f1,
                "recall_deploy_ci95":(float(np.percentile(rb,2.5)),float(np.percentile(rb,97.5))),
                "mean_chrf":(c["chrf"]/c["chrfn"]) if c["chrfn"] else None}

        R={"validity":{"total":N,"parsed":parsed,"empty":empty,
                       "answered":int(answered_mask.sum()),
                       "gold_meds_total":med_total,
                       "gold_meds_answered":gold_meds_ans,
                       "pred_meds_answered":pred_meds_ans},
           "identification_all_cases":id_all,
           "identification_answered":id_ans,
           "fn_split":{"substitution":tax_total(tax),"pure_omission":id_all["fn"]-tax_total(tax)},
           "fp_split":{"substitution":tax_total(tax),"pure_insertion":id_all["fp"]-tax_total(tax)},
           "substitution_taxonomy":dict(tax.most_common()),
           "insertion_triage":dict(ins_tax.most_common()),
           "fields":field_summary,
           "complete_item":{"med_fully_correct":med_full,"med_total":med_total,
                            "med_rate":med_full/med_total if med_total else 0.0,
                            "rx_fully_correct":rx_full,"rx_total":N,
                            "rx_rate":rx_full/N if N else 0.0},
           "_sub":sub_recs,"_unm":unm_recs}

        d=os.path.join(args.out,safe(model)); os.makedirs(d,exist_ok=True)
        clean={k:v for k,v in R.items() if not k.startswith("_")}
        json.dump(clean,open(os.path.join(d,"results.json"),"w",encoding="utf-8"),
                  indent=2,ensure_ascii=False)
        with open(os.path.join(d,"substitutions.jsonl"),"w",encoding="utf-8") as fh:
            for r in sub_recs: fh.write(json.dumps(r,ensure_ascii=False)+"\n")
        with open(os.path.join(d,"unmatched.jsonl"),"w",encoding="utf-8") as fh:
            for r in unm_recs: fh.write(json.dumps(r,ensure_ascii=False)+"\n")
        open(os.path.join(d,"report.md"),"w",encoding="utf-8").write(write_report(model,R))
        summary.append((model,R))
        va=R["validity"]
        print(f"  {model}: valid {100*va['answered']/N:.1f}% | "
              f"F1(all) {100*id_all['f1']:.2f}% [{100*ci_all[0]:.2f},{100*ci_all[1]:.2f}] | "
              f"F1(ans) {100*id_ans['f1']:.2f}%")

    write_leaderboard(args.out,summary,allcase_vec_by_model,idx,args.bootstrap,gold_keys)
    print(f"\nWrote {len(summary)} model folder(s) + LEADERBOARD.md to {args.out}/")

def tax_total(tax): return sum(tax.values())

def pct(x): return f"{100*x:.2f}%"

def write_report(model,R):
    v=R["validity"]; a=R["identification_all_cases"]; an=R["identification_answered"]
    L=[f"# {model}\n",
       "## Validity",
       f"- Answered (valid, non-empty): {v['answered']}/{v['total']} "
       f"({pct(v['answered']/max(v['total'],1))})",
       f"- Parsed records: {v['parsed']} | Empty outputs: {v['empty']}",
       f"- Gold meds (all/answered): {v['gold_meds_total']} / {v['gold_meds_answered']} | "
       f"Pred meds (answered): {v['pred_meds_answered']}\n",
       "## Identification — ALL CASES (fair; invalid = failure)",
       f"- TP {a['tp']} FP {a['fp']} FN {a['fn']}",
       f"- P {pct(a['precision'])} | R {pct(a['recall'])} | **F1 {pct(a['f1'])}** "
       f"(95% CI {pct(a['f1_ci95'][0])}–{pct(a['f1_ci95'][1])})\n",
       "## Identification — ANSWERED ONLY (own denominator)",
       f"- TP {an['tp']} FP {an['fp']} FN {an['fn']}",
       f"- P {pct(an['precision'])} | R {pct(an['recall'])} | F1 {pct(an['f1'])} "
       f"(95% CI {pct(an['f1_ci95'][0])}–{pct(an['f1_ci95'][1])})\n",
       "## Failure decomposition (all cases)",
       f"- FN {a['fn']} = substitution {R['fn_split']['substitution']} + omission {R['fn_split']['pure_omission']}",
       f"- FP {a['fp']} = substitution {R['fp_split']['substitution']} + insertion {R['fp_split']['pure_insertion']}\n",
       "## Substitution taxonomy"]
    for t,n in R["substitution_taxonomy"].items(): L.append(f"- {t}: {n}")
    L.append("\n## Insertion triage")
    for t,n in R["insertion_triage"].items(): L.append(f"- {t}: {n}")
    L.append("\n## Fields (deploy denominator = all gold occurrences)")
    L.append("| field | recall | 95% CI | recall(cond) | precision | F1 | correct | wrong | missing | spurious | chrF |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for f in FIELDS:
        s=R["fields"][f]; cf=f"{s['mean_chrf']:.3f}" if s["mean_chrf"] is not None else "—"
        L.append(f"| {f} | {pct(s['recall_deploy'])} | "
                 f"{pct(s['recall_deploy_ci95'][0])}–{pct(s['recall_deploy_ci95'][1])} | "
                 f"{pct(s['recall_conditional'])} | {pct(s['precision'])} | {pct(s['f1_deploy'])} | "
                 f"{s['correct']} | {s['wrong']} | {s['missing']} | {s['spurious']} | {cf} |")
    ci=R["complete_item"]
    L+=["\n## Complete-item accuracy (strict exact)",
        f"- Medication fully correct: {ci['med_fully_correct']}/{ci['med_total']} ({pct(ci['med_rate'])})",
        f"- Prescription fully correct: {ci['rx_fully_correct']}/{ci['rx_total']} ({pct(ci['rx_rate'])})"]
    return "\n".join(L)

def write_leaderboard(out,summary,vecs,idx,B,gold_keys):
    rows=[(m,R["identification_all_cases"]["f1"],
             R["identification_all_cases"]["f1_ci95"],
             R["validity"]["answered"]/R["validity"]["total"],
             R["identification_answered"]["f1"]) for m,R in summary]
    rows.sort(key=lambda x:-x[1])
    # precompute per-model bootstrap F1 curves on SHARED idx (all-cases)
    curves={}
    for m,_,_,_,_ in rows:
        a=vecs[m]; out_b=np.empty(B)
        for b in range(B):
            s=a[idx[b]].sum(axis=0); _,_,f=prf(*s); out_b[b]=f
        curves[m]=out_b
    # rank-1 probability
    mats=np.vstack([curves[m] for m,_,_,_,_ in rows])   # (n_models,B)
    rank1=np.zeros(len(rows))
    winners=np.argmax(mats,axis=0)
    for w in winners: rank1[w]+=1
    rank1/=B
    L=["# Leaderboard — all-cases F1 (paired prescription-level bootstrap)\n",
       "| rank | model | valid % | F1 (all) | 95% CI | F1 (answered) | P(rank-1) |",
       "|---|---|---|---|---|---|---|"]
    for r,(m,f1,ci,val,f1a) in enumerate(rows,1):
        L.append(f"| {r} | {m} | {pct(val)} | {pct(f1)} | "
                 f"{pct(ci[0])}–{pct(ci[1])} | {pct(f1a)} | {rank1[r-1]:.2f} |")
    L.append("\n## Adjacent-rank paired tests (all-cases F1 difference)")
    L.append("Paired bootstrap: Δ = higher − lower on the SAME resampled prescriptions.")
    L.append("| pair | Δ F1 | 95% CI of Δ | separated? |")
    L.append("|---|---|---|---|")
    for r in range(len(rows)-1):
        m1=rows[r][0]; m2=rows[r+1][0]
        d=curves[m1]-curves[m2]
        lo,hi=np.percentile(d,2.5),np.percentile(d,97.5)
        sep="yes" if lo>0 else "no"
        L.append(f"| {m1} > {m2} | {pct(d.mean())} | {pct(lo)}–{pct(hi)} | {sep} |")
    open(os.path.join(out,"LEADERBOARD.md"),"w",encoding="utf-8").write("\n".join(L))

if __name__=="__main__":
    main()