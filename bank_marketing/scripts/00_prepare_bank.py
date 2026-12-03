"""Prepara Bank Marketing (bank-additional-full.csv, UCI) con el esquema que espera el pipeline.
No elimina duplicados ni particiona: eso lo hace 01_load_eda.py.
Uso: python -I 00_prepare_bank.py RUTA\\bank-additional-full.csv RUTA_PROYECTO\\data\\bank_additional_full.csv
"""
import sys
from pathlib import Path
import pandas as pd

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = pd.read_csv(src, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
assert len(d) == 41188 and d.shape[1] == 21, f"Se esperaban 41188 filas y 21 columnas, hay {d.shape}"
d = d.rename(columns={"emp.var.rate": "emp_var_rate", "cons.price.idx": "cons_price_idx",
                      "cons.conf.idx": "cons_conf_idx", "nr.employed": "nr_employed"})
numeric = ["age", "duration", "campaign", "pdays", "previous", "emp_var_rate",
           "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
categorical = ["job", "marital", "education", "default", "housing", "loan", "month", "day_of_week", "poutcome"]
assert set(d.contact) == {"cellular", "telephone"} and set(d.y) == {"yes", "no"}
d["contact_cellular"] = (d.contact == "cellular").astype(int)   # unica columna binaria (rol de contact_cellular)
d["Subscribed"] = (d.y == "yes").astype(int)                    # objetivo (rol de Subscribed)
out = d[numeric + categorical + ["contact_cellular", "Subscribed"]]
for c in numeric:
    out[c] = pd.to_numeric(out[c], errors="raise")
assert out.notna().all().all()
dst.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dst, index=False)
print(f"Guardado {dst}: {len(out)} filas, {out.shape[1]} columnas, "
      f"{int(out.Subscribed.sum())} positivos ({100*out.Subscribed.mean():.2f} %)")
