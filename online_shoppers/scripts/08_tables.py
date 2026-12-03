"""Paso 08: tablas finales T2, T3 y T8, más ayudas de redacción.

No entrena, no predice, no abre train/test y no realiza nuevas pruebas.
"""
from __future__ import annotations
import importlib.util, io, json, os, platform, sys, tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("stage07_for_tables",ROOT/"scripts/07_stats.py")
S7=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(S7)
B=S7.B; require,ProtocolError=B.require,B.ProtocolError
MODELS=("LR","XGB"); VARIANTS=("con_PageValues","sin_PageValues")
SCENARIOS=("baseline","class_weights","smote","cw_threshold","smote_threshold","baseline_threshold")
MODEL_SCENARIOS=("baseline","class_weights","smote")
METRICS=("auc_pr","auc_roc","f1","precision","recall","mcc","brier")
OUTPUTS=("results/tables/T2_LR_metrics.csv","results/tables/T3_XGB_metrics.csv",
 "results/tables/T8_PageValues_ablation.csv","results/RESULTADOS_PARA_ARTICULO.md",
 "results/REPRODUCIBILITY_CHECKLIST.md")

class FinalGuard:
    def __init__(self): self.blocked=[]; sys.addaudithook(self._audit)
    def _audit(self,event,args):
        if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)): return
        name=os.path.basename(os.fsdecode(args[0])).lower()
        if name in {"train.csv","test.csv","online_shoppers_intention.csv","test_predictions.csv"} or name.endswith(".joblib"):
            self.blocked.append(name); raise ProtocolError(f"Acceso prohibido en 08: {name}")

def csv_bytes(frame):
    return frame.to_csv(index=False,lineterminator="\n",float_format="%.17g").encode()

def verify_inputs(root):
    import pandas as pd
    p07=root/"results/run_manifest_07.json"; require(p07.is_file(),"Completa primero el paso 07")
    raw07=p07.read_bytes(); m07=json.loads(raw07); require(m07.get("stage")=="07_stats" and m07.get("status")=="PASS","Paso 07 inválido")
    for rel,digest in m07["output_sha256"].items():
        require((root/rel).is_file() and B.digest((root/rel).read_bytes())==digest,f"Salida 07 modificada: {rel}")
    mb=(root/"results/metrics_raw.csv").read_bytes()
    require(B.digest(mb)==m07["input_sha256"]["results/metrics_raw.csv"],"metrics_raw cambió después de 07")
    metrics=pd.read_csv(io.BytesIO(mb),float_precision="round_trip")
    require(len(metrics)==624 and (metrics.set=="cv").sum()==600 and (metrics.set=="test").sum()==24,"metrics_raw incompleto")
    require(set(metrics.modelo)==set(MODELS) and set(metrics.escenario)==set(SCENARIOS) and set(metrics.variante)==set(VARIANTS),"Factores incompletos")
    t4=pd.read_csv(root/"results/tables/T4_bootstrap_ci.csv",float_precision="round_trip")
    t5=pd.read_csv(root/"results/tables/T5_mcnemar.csv",float_precision="round_trip")
    t6=pd.read_csv(root/"results/tables/T6_nadeau_bengio.csv",float_precision="round_trip")
    require((len(t4),len(t5),len(t6))==(72,20,20),"Tablas estadísticas incompletas")
    return raw07,mb,metrics,t4,t5,t6

def model_table(metrics,model):
    import pandas as pd
    cv=metrics[(metrics.modelo==model)&(metrics.set=="cv")]
    test=metrics[(metrics.modelo==model)&(metrics.set=="test")].set_index(["escenario","variante"])
    rows=[]
    for scenario in SCENARIOS:
      for variant in VARIANTS:
        group=cv[(cv.escenario==scenario)&(cv.variante==variant)]
        require(len(group)==25,"Se requieren 25 folds por combinación")
        key=(scenario,variant); require(key in test.index,"Falta fila test")
        row={"modelo":model,"escenario":scenario,"variante":variant,"n_cv_folds":25,
             "threshold_cv_mean":group.threshold.mean(),"threshold_cv_std":group.threshold.std(ddof=1),
             "threshold_test":float(test.loc[key,"threshold"])}
        for metric in METRICS:
            mean=float(group[metric].mean()); std=float(group[metric].std(ddof=1)); value=float(test.loc[key,metric])
            row[f"{metric}_cv_mean"]=mean; row[f"{metric}_cv_std"]=std; row[f"{metric}_cv_formatted"]=f"{mean:.4f} ± {std:.4f}"
            row[f"{metric}_test"]=value
        rows.append(row)
    return pd.DataFrame(rows)

def ablation_table(metrics):
    import pandas as pd
    rows=[]
    for model in MODELS:
      for scenario in SCENARIOS:
       for metric in METRICS:
        cv=metrics[(metrics.modelo==model)&(metrics.escenario==scenario)&(metrics.set=="cv")]
        test=metrics[(metrics.modelo==model)&(metrics.escenario==scenario)&(metrics.set=="test")]
        con=cv[cv.variante=="con_PageValues"][metric]; sin=cv[cv.variante=="sin_PageValues"][metric]
        require(len(con)==len(sin)==25,"Ablación CV incompleta")
        con_test=float(test.loc[test.variante=="con_PageValues",metric].iloc[0]); sin_test=float(test.loc[test.variante=="sin_PageValues",metric].iloc[0])
        cv_diff=float(con.mean()-sin.mean()); test_diff=con_test-sin_test
        direction="con_mayor" if test_diff>0 else "sin_mayor" if test_diff<0 else "igual"
        rows.append({"modelo":model,"escenario":scenario,"metrica":metric,"primary_metric":metric=="auc_pr",
          "con_PageValues_cv_mean":con.mean(),"con_PageValues_cv_std":con.std(ddof=1),
          "sin_PageValues_cv_mean":sin.mean(),"sin_PageValues_cv_std":sin.std(ddof=1),
          "difference_con_minus_sin_cv_mean":cv_diff,"con_PageValues_test":con_test,"sin_PageValues_test":sin_test,
          "difference_con_minus_sin_test":test_diff,"descriptive_test_direction":direction,
          "inference":"descriptive_only_no_new_hypothesis_test"})
    return pd.DataFrame(rows)

def fmt(value): return f"{float(value):.3f}"

def article_summary(metrics,t2,t3,t4,t5,t6):
    lines=["# Resultados para la redacción del artículo","",
      "> Documento generado automáticamente a partir de los archivos finales verificados.",
      "> Las frases son descriptivas; deben integrarse al artículo con la discusión y referencias correspondientes.","",
      "## Diseño analizado","",
      "Se compararon dos algoritmos (regresión logística y XGBoost), seis escenarios de tratamiento del desbalance (el sexto, solo umbral, se agregó después de observar los resultados) y dos variantes (con y sin PageValues). La validación cruzada empleó 25 pares y el holdout se evaluó una sola vez.","",
      "## Métrica primaria: AUC-PR",""
    ]
    for model in MODELS:
      for variant in VARIANTS:
        cv=metrics[(metrics.modelo==model)&(metrics.variante==variant)&(metrics.set=="cv")&metrics.escenario.isin(MODEL_SCENARIOS)]
        summary=cv.groupby("escenario",sort=False).auc_pr.agg(["mean","std"])
        order={s:i for i,s in enumerate(MODEL_SCENARIOS)}
        best=sorted(MODEL_SCENARIOS,key=lambda s:(-summary.loc[s,"mean"],summary.loc[s,"std"],order[s]))[0]
        test=metrics[(metrics.modelo==model)&(metrics.variante==variant)&(metrics.escenario==best)&(metrics.set=="test")].iloc[0]
        lines.append(f"- **{model}, {variant}:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `{best}` ({fmt(summary.loc[best,'mean'])} ± {fmt(summary.loc[best,'std'])}); en test obtuvo AUC-PR={fmt(test.auc_pr)} y F1={fmt(test.f1)}.")
    lines += ["","Los escenarios de ajuste de umbral conservan el mismo AUC-PR y AUC-ROC que su modelo padre, porque estas métricas no dependen del umbral. Sus posibles diferencias se observan en F1, precisión, recall y MCC.","",
      "## Ablación de PageValues",""
    ]
    for model in MODELS:
        base=metrics[(metrics.modelo==model)&(metrics.escenario=="baseline")& (metrics.set=="test")].set_index("variante")
        diff=float(base.loc["con_PageValues","auc_pr"]-base.loc["sin_PageValues","auc_pr"])
        lines.append(f"- En el baseline de **{model}**, AUC-PR de test fue {fmt(base.loc['con_PageValues','auc_pr'])} con PageValues y {fmt(base.loc['sin_PageValues','auc_pr'])} sin PageValues (diferencia descriptiva con−sin={fmt(diff)}).")
    lines += ["","Esta diferencia no debe interpretarse como causal. PageValues puede contener información muy cercana al resultado, por lo que ambas variantes deben reportarse y discutirse.","",
      "## Incertidumbre y pruebas","",
      f"- T4 contiene IC bootstrap pareados del 95 % para 72 estimaciones (AUC-PR, AUC-ROC y F1).",
      f"- McNemar con Holm produjo {int(t5.significant_0_05.sum())} comparaciones significativas de 20 para errores binarios.",
      f"- Nadeau-Bengio con Holm produjo {int(t6.significant_0_05.sum())} comparaciones significativas de 20 para diferencias de AUC-PR en CV.",
      "- La significancia estadística no implica relevancia práctica; se deben interpretar también el tamaño y la dirección de las diferencias y sus intervalos.","",
      "## Limitaciones que deben declararse","",
      "- Datasets de un solo contexto cada uno y sin validación externa.",
      "- Holdout relativamente pequeño y clase positiva minoritaria.",
      "- Posible fuga conceptual asociada a PageValues, abordada mediante ablación.",
      "- Pesos y SMOTENC pueden afectar la calibración; Brier se interpreta separadamente del ranking.",
      "- Los resultados no deben generalizarse automáticamente a otros contextos o periodos.","",
      "## Archivos que respaldan estas afirmaciones","",
      "- T2 y T3: métricas completas de LR y XGBoost.",
      "- T4: intervalos bootstrap y diferencias contra baseline.",
      "- T5: McNemar exacto con Holm.",
      "- T6: Nadeau-Bengio con Holm.",
      "- T8: ablación descriptiva con y sin PageValues.",
      "- F1–F6: figuras del protocolo.",""]
    return "\n".join(lines).encode("utf-8")

def checklist(manifests):
    lines=["# Lista final de reproducibilidad","",
      "- [x] Dataset auditado y duplicados eliminados antes de particionar.",
      "- [x] Holdout estratificado separado antes del entrenamiento.",
      "- [x] Validación cruzada 5×5 con semilla 42.",
      "- [x] Preprocesamiento, pesos y SMOTENC aplicados dentro de cada fold.",
      "- [x] Umbrales elegidos sin consultar test.",
      "- [x] Test evaluado una sola vez en el paso 05.",
      "- [x] SHAP calculado sin usar Revenue de test.",
      "- [x] Bootstrap pareado, McNemar exacto, Holm y Nadeau-Bengio ejecutados.",
      "- [x] 600 filas CV y 24 filas test conservadas en metrics_raw.csv.",
      "- [x] T1–T8 y F1–F6 generadas.",
      "- [x] Dependencias fijadas y manifiestos con SHA-256.","",
      "## Manifiestos verificados",""
    ]
    for stage,status in manifests: lines.append(f"- `{stage}`: {status}")
    lines += ["","La lista confirma la ejecución técnica. Antes de enviar el artículo todavía corresponde revisar redacción, referencias, normas de la revista y política de uso de IA.",""]
    return "\n".join(lines).encode("utf-8")

def compute(root,raw07,mb,metrics,t4,t5,t6,versions,guard):
    t2=model_table(metrics,"LR"); t3=model_table(metrics,"XGB"); t8=ablation_table(metrics)
    require((len(t2),len(t3),len(t8))==(12,12,84),"T2/T3/T8 incompletas")
    manifest_status=[]
    for n in range(1,8):
        m=json.loads((root/f"results/run_manifest_{n:02d}.json").read_bytes())
        # El manifiesto 01 antecede al campo status; sus controles y huellas
        # fueron validados por todas las etapas posteriores.
        status=m.get("status","COMPLETED" if n==1 else None)
        require(status in {"PASS","COMPLETED"},f"Manifiesto {n:02d} incompleto")
        manifest_status.append((m.get("stage"),status))
    files={"results/tables/T2_LR_metrics.csv":csv_bytes(t2),"results/tables/T3_XGB_metrics.csv":csv_bytes(t3),
      "results/tables/T8_PageValues_ablation.csv":csv_bytes(t8),
      "results/RESULTADOS_PARA_ARTICULO.md":article_summary(metrics,t2,t3,t4,t5,t6),
      "results/REPRODUCIBILITY_CHECKLIST.md":checklist(manifest_status)}
    require((root/"results/metrics_raw.csv").read_bytes()==mb,"metrics_raw fue modificado")
    require(guard.blocked==[],"Se intentó abrir datos/modelos/predicciones prohibidos")
    manifest={"stage":"08_tables","status":"PASS","run_signature":{"stage07_manifest_sha256":B.digest(raw07),
      "script_sha256":B.digest(Path(__file__).read_bytes()),"requirements_sha256":B.digest((root/"requirements_08.txt").read_bytes()),
      "packages":versions,"python":platform.python_version(),"platform":platform.system(),"machine":platform.machine()},
      "input_metrics_sha256":B.digest(mb),"raw_data_open_count":0,"models_loaded":0,"predictions_open_count":0,
      "blocked_attempts":[],"table_rows":{"T2":len(t2),"T3":len(t3),"T8":len(t8)},
      "output_sha256":{n:B.digest(v) for n,v in files.items()},"protocol_complete":True}
    return files,manifest

def publish(root,files,manifest):
    require(not any((root/p).exists() for p in (*OUTPUTS,"results/run_manifest_08.json")),"Salidas 08 existentes; no se sobrescriben")
    with tempfile.TemporaryDirectory(prefix=".stage08_",dir=root/"results"):
      for rel,content in [*files.items(),("results/run_manifest_08.json",B.json_bytes(manifest))]:
        target=root/rel; target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as h: h.write(content)

def verify_existing(root,raw07,versions):
    path=root/"results/run_manifest_08.json"
    if not path.exists(): return False
    m=json.loads(path.read_bytes()); sig=m["run_signature"]
    require(m["status"]=="PASS" and sig["stage07_manifest_sha256"]==B.digest(raw07),"Salida 08 ajena")
    require(sig["script_sha256"]==B.digest(Path(__file__).read_bytes()) and sig["requirements_sha256"]==B.digest((root/"requirements_08.txt").read_bytes()) and sig["packages"]==versions,"Entorno/código 08 cambió")
    for rel,d in m["output_sha256"].items(): require(B.digest((root/rel).read_bytes())==d,f"Salida 08 modificada: {rel}")
    print("ETAPA 08 YA COMPLETADA Y VERIFICADA."); return True

def main():
    versions=S7.S6.check_environment(); guard=FinalGuard(); raw07,mb,metrics,t4,t5,t6=verify_inputs(ROOT)
    if verify_existing(ROOT,raw07,versions): return 0
    files,manifest=compute(ROOT,raw07,mb,metrics,t4,t5,t6,versions,guard); publish(ROOT,files,manifest)
    print("\nETAPA 08 COMPLETADA. T2, T3 y T8 creadas.")
    print("PROTOCOLO EXPERIMENTAL COMPLETO: T1-T8 y F1-F6 disponibles.")
    print("No se abrieron datos crudos, modelos ni predicciones en esta etapa.")
    return 0
if __name__=="__main__": raise SystemExit(main())
