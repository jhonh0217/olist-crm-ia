"""Funciones compartidas por el notebook (entrenamiento) y la app (predicción).

Usar el mismo código en ambos lados evita que la app prepare los datos de una
forma distinta a como se entrenaron los modelos. La app no necesita PyTorch ni
scikit-learn: la regresión y la red se guardan como matrices de pesos y se
evalúan con NumPy.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
DIR_MODELOS = RAIZ / "modelos"

# ---------------------------------------------------------------- variables
NUMERICAS = [
    "precio_total", "flete_total", "n_articulos", "n_productos", "n_vendedores",
    "cuotas", "peso_kg", "volumen_l", "fotos", "largo_descripcion",
    "dias_vs_promesa", "dias_espera", "dias_prometidos", "dias_aprobacion",
    "distancia_km", "vendedor_resenas", "vendedor_tasa_insatisfechos",
]
BINARIAS = ["entregado", "despachado", "despacho_tarde"]
CATEGORICAS = ["categoria", "medio_pago", "estado_cliente"]
VARIABLES = NUMERICAS + BINARIAS + CATEGORICAS

# Variables con cola larga: se comprimen con log(1 + x) antes de estandarizar
CON_LOG = ["precio_total", "flete_total", "n_articulos", "n_productos", "n_vendedores",
           "cuotas", "peso_kg", "volumen_l", "fotos", "largo_descripcion", "dias_espera",
           "dias_prometidos", "dias_aprobacion", "distancia_km", "vendedor_resenas"]

ETIQUETAS = {
    "precio_total": "Precio total (R$)", "flete_total": "Flete (R$)",
    "n_articulos": "N.º de artículos", "n_productos": "Productos distintos",
    "n_vendedores": "N.º de vendedores", "cuotas": "Cuotas del pago",
    "peso_kg": "Peso (kg)", "volumen_l": "Volumen (litros)", "fotos": "Fotos del anuncio",
    "largo_descripcion": "Largo de la descripción",
    "dias_vs_promesa": "Días frente a la promesa", "dias_espera": "Días de espera",
    "dias_prometidos": "Días prometidos", "dias_aprobacion": "Días hasta aprobar el pago",
    "distancia_km": "Distancia (km)", "vendedor_resenas": "Reseñas previas del vendedor",
    "vendedor_tasa_insatisfechos": "Insatisfechos previos del vendedor",
    "entregado": "Ya entregado", "despachado": "Ya despachado",
    "despacho_tarde": "Vendedor despachó tarde", "categoria": "Categoría",
    "medio_pago": "Medio de pago", "estado_cliente": "Estado del cliente",
}
NOMBRES_MODELO = {"logistica": "Regresión logística", "lightgbm": "LightGBM", "red": "Red neuronal"}
COLORES = {"logistica": "#8493b5", "lightgbm": "#0a4ee4", "red": "#14a3a3"}


# ---------------------------------------------------------- preprocesamiento
class Preprocesador:
    """Imputa, transforma y codifica. Se ajusta SOLO con entrenamiento."""

    def __init__(self, params=None):
        self.p = params

    def ajustar(self, df, min_frecuencia=300):
        p = {"mediana": {c: float(df[c].median()) for c in NUMERICAS}, "media": {}, "desv": {}}
        # Límites para que un valor extremo no domine a los modelos lineales
        p["limites"] = {c: [float(df[c].quantile(0.001)), float(df[c].quantile(0.999))]
                        for c in NUMERICAS}
        p["niveles"] = {}
        for c in CATEGORICAS:
            n = df[c].value_counts()
            p["niveles"][c] = ["otras"] + sorted(k for k in n[n >= min_frecuencia].index if k != "otras")
        self.p = p
        x = self._continuas(df)
        p["media"] = dict(zip(NUMERICAS, x.mean(0).tolist()))
        p["desv"] = dict(zip(NUMERICAS, np.maximum(x.std(0), 1e-6).tolist()))
        return self

    def _continuas(self, df):
        cols = []
        for c in NUMERICAS:
            v = df[c].astype(float).fillna(self.p["mediana"][c]).clip(*self.p["limites"][c])
            cols.append(np.log1p(v.clip(lower=0)) if c in CON_LOG else v)
        return np.column_stack(cols).astype(float)

    def codigos(self, df):
        """Índice entero de cada categoría; las raras o nuevas van a 0 ('otras')."""
        sal = []
        for c in CATEGORICAS:
            mapa = {k: i for i, k in enumerate(self.p["niveles"][c])}
            sal.append(df[c].astype(object).map(mapa).fillna(0).astype(int).to_numpy())
        return np.column_stack(sal)

    def densas(self, df):
        """Numéricas estandarizadas + binarias (entrada de la red)."""
        x = self._continuas(df)
        media = np.array([self.p["media"][c] for c in NUMERICAS])
        desv = np.array([self.p["desv"][c] for c in NUMERICAS])
        return np.hstack([(x - media) / desv, df[BINARIAS].astype(float).to_numpy()])

    def one_hot(self, df):
        """Entrada de la regresión logística."""
        cod = self.codigos(df)
        partes = [self.densas(df)]
        for j, c in enumerate(CATEGORICAS):
            partes.append(np.eye(len(self.p["niveles"][c]))[cod[:, j]])
        return np.hstack(partes)

    def nombres_one_hot(self):
        return NUMERICAS + BINARIAS + [f"{c}={k}" for c in CATEGORICAS for k in self.p["niveles"][c]]

    def arboles(self, df):
        """Entrada de LightGBM: sin escalar, conserva los nulos."""
        return np.hstack([df[NUMERICAS + BINARIAS].astype(float).to_numpy(),
                          self.codigos(df).astype(float)])


# ---------------------------------------------------------------- predicción
def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def predecir_logistica(pesos, pre, df):
    return sigmoide(pre.one_hot(df) @ pesos["coef"] + pesos["intercepto"])


def predecir_red(pesos, pre, df):
    """Paso hacia adelante del MLP: embeddings -> densa+ReLU (x2) -> sigmoide."""
    cod = pre.codigos(df)
    h = np.hstack([pesos[f"emb{j}"][cod[:, j]] for j in range(len(CATEGORICAS))] + [pre.densas(df)])
    n = int(pesos["n_capas"])
    for k in range(n):
        h = h @ pesos[f"W{k}"].T + pesos[f"b{k}"]
        if k < n - 1:
            h = np.maximum(h, 0)
    return sigmoide(h[:, 0])


class Modelos:
    """Carga los tres modelos entrenados y predice con cualquiera de ellos."""

    def __init__(self, carpeta=DIR_MODELOS):
        import lightgbm as lgb
        carpeta = Path(carpeta)
        self.meta = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
        self.pre = Preprocesador(json.loads((carpeta / "preprocesador.json").read_text(encoding="utf-8")))
        self.log = dict(np.load(carpeta / "logistica.npz"))
        self.red = dict(np.load(carpeta / "red_neuronal.npz"))
        self.gbm = lgb.Booster(model_str=(carpeta / "lightgbm.txt").read_text(encoding="utf-8"))

    def predecir(self, df, modelo):
        if modelo == "logistica":
            return predecir_logistica(self.log, self.pre, df)
        if modelo == "red":
            return predecir_red(self.red, self.pre, df)
        return self.gbm.predict(self.pre.arboles(df))

    def explicar(self, df):
        """Aporte de cada variable (valores SHAP de LightGBM, en log-odds)."""
        c = self.gbm.predict(self.pre.arboles(df), pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=VARIABLES, index=df.index)
