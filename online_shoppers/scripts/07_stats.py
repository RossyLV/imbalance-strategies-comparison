"""Paso 07: estadística sobre predicciones congeladas; no abre train/test ni modelos."""
from __future__ import annotations
import importlib.util, io, json, os, platform, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stage06_for_stats", ROOT / "scripts/06_shap.py")
S6 = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(S6)
B = S6.B; require, ProtocolError = B.require, B.ProtocolError
SEED, N_BOOTSTRAP, ALPHA = 42, 2000, .05
MODELS = ("LR", "XGB")
VARIANTS = ("con_PageValues", "sin_PageValues")
SCENARIOS = ("baseline", "class_weights", "smote", "cw_threshold", "smote_threshold", "baseline_threshold")
NON_BASELINE = SCENARIOS[1:]
BOOT_METRICS = ("auc_pr", "auc_roc", "f1")
CORRECTION = 1/25 + 1/4
DECISION = {"approved_by":"usuario", "date":"2026-11-11", "bootstrap_repetitions":2000,
 "bootstrap":"ordinary_paired_same_indices_seed_42", "ci":"percentile_95_linear",
 "mcnemar":"exact_two_sided", "holm":"five_comparisons_per_model_and_variant",
 "nadeau_bengio":"auc_pr_factor_1_over_25_plus_1_over_4_df_24"}
OUTPUTS = ("results/stats_raw.csv", "results/tables/T4_bootstrap_ci.csv",
 "results/tables/T5_mcnemar.csv", "results/tables/T6_nadeau_bengio.csv",
 "results/figures/F6_auc_pr_ci.png")

class FrozenGuard:
    def __init__(self):
        self.blocked=[]; sys.addaudithook(self._audit)
    def _audit(self,event,args):
        if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)): return
        name=os.path.basename(os.fsdecode(args[0])).lower()
        if name in {"train.csv","test.csv","online_shoppers_intention.csv"} or name.endswith(".joblib"):
            self.blocked.append(name); raise ProtocolError(f"Acceso prohibido en 07: {name}")

def csv_bytes(frame):
    return frame.to_csv(index=False,lineterminator="\n",float_format="%.17g").encode()

def holm_adjust(values):
    p=np.asarray(values,float)
    require(p.ndim==1 and len(p)>0 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"p-values inválidos")
    order=np.argsort(p,kind="stable"); ranked=p[order]
    adj_ranked=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*ranked))
    adjusted=np.empty_like(adj_ranked); adjusted[order]=adj_ranked
    return adjusted

def verify_inputs(root):
    import pandas as pd
    p05=root/"results/run_manifest_05.json"; p06=root/"results/run_manifest_06.json"
    require(p05.is_file() and p06.is_file(),"Completa primero 05 y 06")
    raw05,raw06=p05.read_bytes(),p06.read_bytes(); m05,m06=json.loads(raw05),json.loads(raw06)
    require(m05.get("status")==m06.get("status")=="PASS","Manifiesto anterior inválido")
    for rel,digest in m05["output_sha256"].items():
        if rel.endswith(".joblib"): continue
        require((root/rel).is_file() and B.digest((root/rel).read_bytes())==digest,f"Salida 05 modificada: {rel}")
    for rel,digest in m06["output_sha256"].items():
        require((root/rel).is_file() and B.digest((root/rel).read_bytes())==digest,f"Salida 06 modificada: {rel}")
    mb=(root/"results/metrics_raw.csv").read_bytes(); pb=(root/"results/predictions/test_predictions.csv").read_bytes()
    require(B.digest(mb)==m06["metrics_raw_preserved_sha256"],"metrics_raw cambió")
    require(B.digest(pb)==m06["frozen_predictions_preserved_sha256"],"Predicciones cambiaron")
    metrics=pd.read_csv(io.BytesIO(mb),float_precision="round_trip")
    pred=pd.read_csv(io.BytesIO(pb),float_precision="round_trip")
    require(len(metrics)==624 and (metrics.set=="cv").sum()==600 and (metrics.set=="test").sum()==24,"Métricas incompletas")
    require(len(pred)==24*2441 and not pred.duplicated(["modelo","escenario","variante","source_row_id"]).any(),"Predicciones incompletas")
    return raw05,raw06,mb,pb,metrics,pred

def combinations(pred):
    combos=[]; ids=y=None
    for model in MODELS:
      for scenario in SCENARIOS:
       for variant in VARIANTS:
        f=pred[(pred.modelo==model)&(pred.escenario==scenario)&(pred.variante==variant)].sort_values("source_row_id")
        require(len(f)==2441 and set(f.y_true)=={0,1},"Combinación test inválida")
        current_ids=f.source_row_id.to_numpy(int); current_y=f.y_true.to_numpy(int)
        if ids is None: ids,y=current_ids,current_y
        else: require(np.array_equal(ids,current_ids) and np.array_equal(y,current_y),"Test desalineado")
        prob=f.probability.to_numpy(float); binary=f.prediction.to_numpy(int); threshold=f.threshold.to_numpy(float)
        require(np.array_equal(binary,(prob>=threshold).astype(int)),"Predicción/umbral desalineados")
        combos.append({"modelo":model,"escenario":scenario,"variante":variant,"prob":prob,"binary":binary})
    require(len(combos)==24,"Faltan combinaciones")
    return combos,ids,y

def metric_triplet(y,prob,binary):
    from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
    return np.array([average_precision_score(y,prob),roc_auc_score(y,prob),f1_score(y,binary,zero_division=0)],float)

def bootstrap(combos,y,metrics):
    import pandas as pd
    rng=np.random.default_rng(SEED); draws=np.empty((N_BOOTSTRAP,len(y)),np.int32); rejected=0
    for r in range(N_BOOTSTRAP):
      while True:
        idx=rng.integers(0,len(y),len(y),dtype=np.int32)
        if np.unique(y[idx]).size==2: draws[r]=idx; break
        rejected+=1
    values=np.empty((24,N_BOOTSTRAP,3),float)
    for r,idx in enumerate(draws):
      yd=y[idx]; rank_cache={}
      for j,c in enumerate(combos):
        key=(c["modelo"],c["variante"],"baseline" if c["escenario"] in {"baseline","baseline_threshold"} else
             "class_weights" if c["escenario"] in {"class_weights","cw_threshold"} else "smote")
        if key not in rank_cache:
          rank_cache[key]=metric_triplet(yd,c["prob"][idx],c["binary"][idx])[:2]
        values[j,r,:2]=rank_cache[key]
        from sklearn.metrics import f1_score
        values[j,r,2]=f1_score(yd,c["binary"][idx],zero_division=0)
      if (r+1)%250==0: print(f"Bootstrap pareado: {r+1}/2000 repeticiones.",flush=True)
    require(np.isfinite(values).all(),"Bootstrap no finito")
    point_table=metrics[metrics.set=="test"].set_index(["modelo","escenario","variante"])
    lookup={(c["modelo"],c["escenario"],c["variante"]):i for i,c in enumerate(combos)}
    raw=[]; table=[]
    for j,c in enumerate(combos):
      base=lookup[(c["modelo"],"baseline",c["variante"])]
      point=metric_triplet(y,c["prob"],c["binary"]); base_point=metric_triplet(y,combos[base]["prob"],combos[base]["binary"])
      key=(c["modelo"],c["escenario"],c["variante"])
      for k,metric in enumerate(BOOT_METRICS):
        require(np.isclose(point[k],point_table.loc[key,metric],rtol=0,atol=1e-12),f"Métrica congelada no reproducible: {key}/{metric}")
        sample=values[j,:,k]; diff=sample-values[base,:,k]
        lo,hi=np.quantile(sample,[.025,.975],method="linear"); dlo,dhi=np.quantile(diff,[.025,.975],method="linear")
        table.append({"modelo":c["modelo"],"escenario":c["escenario"],"variante":c["variante"],"metrica":metric,
          "estimacion_test":point[k],"ci95_low":lo,"ci95_high":hi,"diferencia_vs_baseline":point[k]-base_point[k],
          "diferencia_ci95_low":dlo,"diferencia_ci95_high":dhi,"n_bootstrap":N_BOOTSTRAP,"metodo":"paired_ordinary_percentile"})
        for rep,(v,d) in enumerate(zip(sample,diff),1):
          raw.append({"analisis":"bootstrap","replicate":rep,"repeat":np.nan,"fold":np.nan,"source_row_id":np.nan,
           "modelo":c["modelo"],"escenario":c["escenario"],"variante":c["variante"],"metrica":metric,
           "value":v,"difference_vs_baseline":d,"baseline_correct":np.nan,"scenario_correct":np.nan,"discordance":""})
    return pd.DataFrame(raw),pd.DataFrame(table),rejected

def mcnemar(combos,ids,y):
    import pandas as pd
    from scipy.stats import binomtest
    lookup={(c["modelo"],c["escenario"],c["variante"]):c for c in combos}; raw=[]; table=[]
    for model in MODELS:
      for variant in VARIANTS:
        bc=lookup[(model,"baseline",variant)]["binary"]==y; family=[]
        for scenario in NON_BASELINE:
          sc=lookup[(model,scenario,variant)]["binary"]==y
          n01=int(np.sum(bc&~sc)); n10=int(np.sum(~bc&sc)); n=n01+n10
          p=1. if n==0 else float(binomtest(n01,n,.5,alternative="two-sided").pvalue)
          family.append({"modelo":model,"variante":variant,"escenario":scenario,
           "baseline_correct_scenario_wrong_n01":n01,"baseline_wrong_scenario_correct_n10":n10,"discordant_total":n,
           "accuracy_difference_scenario_minus_baseline":(n10-n01)/len(y),"p_raw":p})
          label=np.where(bc==sc,"concordant",np.where(bc,"baseline_only_correct","scenario_only_correct"))
          for rid,b,s,lbl in zip(ids,bc,sc,label): raw.append({"analisis":"mcnemar_pair","replicate":np.nan,"repeat":np.nan,"fold":np.nan,
           "source_row_id":rid,"modelo":model,"escenario":scenario,"variante":variant,"metrica":"binary_correctness",
           "value":np.nan,"difference_vs_baseline":np.nan,"baseline_correct":bool(b),"scenario_correct":bool(s),"discordance":lbl})
        for row,padj in zip(family,holm_adjust([x["p_raw"] for x in family])):
          row.update({"p_holm":padj,"significant_0_05":bool(padj<.05),"test":"exact_two_sided_mcnemar","holm_family_size":5}); table.append(row)
    return pd.DataFrame(raw),pd.DataFrame(table)

def nadeau_bengio(metrics):
    import pandas as pd
    from scipy.stats import t
    cv=metrics[metrics.set=="cv"]; raw=[]; table=[]
    for model in MODELS:
      for variant in VARIANTS:
        base=cv[(cv.modelo==model)&(cv.escenario=="baseline")&(cv.variante==variant)].set_index(["repeat","fold"]).sort_index().auc_pr
        require(len(base)==25,"Baseline CV incompleto"); family=[]
        for scenario in NON_BASELINE:
          cur=cv[(cv.modelo==model)&(cv.escenario==scenario)&(cv.variante==variant)].set_index(["repeat","fold"]).sort_index().auc_pr
          require(cur.index.equals(base.index),"Pares CV desalineados")
          d=cur.to_numpy()-base.to_numpy(); mean=float(d.mean()); sd=float(d.std(ddof=1)); se=float(np.sqrt(CORRECTION*sd**2))
          if se==0: stat,p=(0.,1.) if mean==0 else (float(np.sign(mean)*np.inf),0.)
          else: stat=mean/se; p=float(2*t.sf(abs(stat),24))
          crit=float(t.ppf(.975,24)); family.append({"modelo":model,"variante":variant,"escenario":scenario,
           "mean_auc_pr_difference":mean,"sample_std_difference":sd,"corrected_standard_error":se,"t_statistic":stat,
           "degrees_of_freedom":24,"ci95_low":mean-crit*se,"ci95_high":mean+crit*se,"p_raw":p,
           "correction_factor":CORRECTION,"validation_train_ratio":.25})
          for (repeat,fold),v in zip(base.index,d): raw.append({"analisis":"nadeau_bengio_cv_difference","replicate":np.nan,
           "repeat":repeat,"fold":fold,"source_row_id":np.nan,"modelo":model,"escenario":scenario,"variante":variant,
           "metrica":"auc_pr","value":v,"difference_vs_baseline":v,"baseline_correct":np.nan,"scenario_correct":np.nan,"discordance":""})
        for row,padj in zip(family,holm_adjust([x["p_raw"] for x in family])):
          row.update({"p_holm":padj,"significant_0_05":bool(padj<.05),"test":"nadeau_bengio_corrected_t","holm_family_size":5}); table.append(row)
    return pd.DataFrame(raw),pd.DataFrame(table)

def figure(t4):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data=t4[t4.metrica=="auc_pr"]; fig,axes=plt.subplots(1,2,figsize=(14,6),sharey=True); x=np.arange(len(SCENARIOS))
    colors={"con_PageValues":"#4C78A8","sin_PageValues":"#F58518"}; offsets={"con_PageValues":-.12,"sin_PageValues":.12}
    for ax,model in zip(axes,MODELS):
      for variant in VARIANTS:
        s=data[(data.modelo==model)&(data.variante==variant)].set_index("escenario").loc[list(SCENARIOS)]
        y=s.estimacion_test.to_numpy(); lo=s.ci95_low.to_numpy(); hi=s.ci95_high.to_numpy()
        ax.errorbar(x+offsets[variant],y,yerr=np.vstack([y-lo,hi-y]),fmt="o",capsize=4,color=colors[variant],label=variant)
      ax.set_title(model); ax.set_xticks(x,SCENARIOS,rotation=25,ha="right"); ax.grid(axis="y",alpha=.25); ax.set_xlabel("Escenario")
    axes[0].set_ylabel("AUC-PR en test (IC bootstrap 95 %)"); axes[1].legend(); fig.suptitle("F6. AUC-PR con IC bootstrap pareado")
    fig.tight_layout(rect=(0,0,1,.94)); buf=io.BytesIO(); fig.savefig(buf,format="png",dpi=300,metadata={"Software":"matplotlib 3.9.2"}); plt.close(fig)
    return buf.getvalue()

def compute(root,raw05,raw06,mb,pb,metrics,pred,versions,guard):
    import pandas as pd
    combos,ids,y=combinations(pred); braw,t4,rejected=bootstrap(combos,y,metrics); mraw,t5=mcnemar(combos,ids,y); nraw,t6=nadeau_bengio(metrics)
    stats=pd.concat([braw,mraw,nraw],ignore_index=True)
    require((len(braw),len(mraw),len(nraw),len(t4),len(t5),len(t6))==(144000,20*len(y),500,72,20,20),"Conteos estadísticos incorrectos")
    files={"results/stats_raw.csv":csv_bytes(stats),"results/tables/T4_bootstrap_ci.csv":csv_bytes(t4),
     "results/tables/T5_mcnemar.csv":csv_bytes(t5),"results/tables/T6_nadeau_bengio.csv":csv_bytes(t6),"results/figures/F6_auc_pr_ci.png":figure(t4)}
    require((root/"results/metrics_raw.csv").read_bytes()==mb and (root/"results/predictions/test_predictions.csv").read_bytes()==pb,"Entradas modificadas")
    require(guard.blocked==[],"Acceso prohibido detectado")
    manifest={"stage":"07_stats","status":"PASS","decision":DECISION,"run_signature":{"stage05_manifest_sha256":B.digest(raw05),
     "stage06_manifest_sha256":B.digest(raw06),"script_sha256":B.digest(Path(__file__).read_bytes()),
     "requirements_sha256":B.digest((root/"requirements_07.txt").read_bytes()),"packages":versions,"python":platform.python_version(),
     "platform":platform.system(),"machine":platform.machine()},"input_sha256":{"results/metrics_raw.csv":B.digest(mb),
     "results/predictions/test_predictions.csv":B.digest(pb)},"test_csv_open_count":0,"models_loaded":0,"blocked_attempts":[],
     "bootstrap_rejected_single_class_draws":rejected,"raw_rows":{"bootstrap":len(braw),"mcnemar":len(mraw),"nadeau_bengio":len(nraw),"total":len(stats)},
     "output_sha256":{n:B.digest(v) for n,v in files.items()},"next_stage":"08_tables"}
    return files,manifest

def publish(root,files,manifest):
    require(not any((root/p).exists() for p in (*OUTPUTS,"results/run_manifest_07.json")),"Salidas 07 existentes; no se sobrescriben")
    with tempfile.TemporaryDirectory(prefix=".stage07_",dir=root/"results") as temp:
      for rel,content in [*files.items(),("results/run_manifest_07.json",B.json_bytes(manifest))]:
        target=root/rel; target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as h: h.write(content)

def verify_existing(root,raw05,raw06,versions):
    path=root/"results/run_manifest_07.json"
    if not path.exists(): return False
    m=json.loads(path.read_bytes()); sig=m["run_signature"]
    require(m["status"]=="PASS" and sig["stage05_manifest_sha256"]==B.digest(raw05) and sig["stage06_manifest_sha256"]==B.digest(raw06),"Salida 07 ajena")
    require(sig["script_sha256"]==B.digest(Path(__file__).read_bytes()) and sig["requirements_sha256"]==B.digest((root/"requirements_07.txt").read_bytes()) and sig["packages"]==versions,"Entorno/código 07 cambió")
    for rel,d in m["output_sha256"].items(): require(B.digest((root/rel).read_bytes())==d,f"Salida 07 modificada: {rel}")
    print("ETAPA 07 YA COMPLETADA Y VERIFICADA."); return True

def main():
    versions=S6.check_environment(); guard=FrozenGuard(); raw05,raw06,mb,pb,metrics,pred=verify_inputs(ROOT)
    if verify_existing(ROOT,raw05,raw06,versions): return 0
    files,manifest=compute(ROOT,raw05,raw06,mb,pb,metrics,pred,versions,guard); publish(ROOT,files,manifest)
    print("\nETAPA 07 COMPLETADA."); print("T4, T5, T6 y F6 creadas; test crudo no abierto; 0 modelos cargados.")
    print("Confirma esta salida antes de preparar 08_tables."); return 0
if __name__=="__main__": raise SystemExit(main())
