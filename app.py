"""OLIST CRM IA: alerta temprana de clientes insatisfechos. ACA 1, Aprendizaje Automático, CUN.

Ejecutar:  streamlit run app.py
"""
import base64

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import COLORES, ETIQUETAS, NOMBRES_MODELO, RAIZ, VARIABLES, Modelos

# Los enlaces vacíos no se muestran
ENLACES = {"Video de sustentación": "", "Código en GitHub": "https://github.com/jhonh0217/olist-crm-ia",
           "Notebook": "https://github.com/jhonh0217/olist-crm-ia/blob/main/ACA1_Olist_Insatisfaccion.ipynb"}

st.set_page_config(page_title="OLIST CRM IA", page_icon=":material/radar:", layout="wide")

CATEGORIAS = {
    "otras": "Otras", "sin_categoria": "Sin categoría", "automotivo": "Automotriz", "bebes": "Bebés",
    "beleza_saude": "Belleza y salud", "brinquedos": "Juguetes", "cama_mesa_banho": "Cama, mesa y baño",
    "casa_construcao": "Construcción del hogar", "consoles_games": "Consolas y videojuegos",
    "construcao_ferramentas_construcao": "Herramientas de construcción", "cool_stuff": "Novedades",
    "eletrodomesticos": "Electrodomésticos", "eletronicos": "Electrónica", "eletroportateis": "Electrodomésticos pequeños",
    "esporte_lazer": "Deporte y ocio", "fashion_bolsas_e_acessorios": "Bolsos y accesorios",
    "ferramentas_jardim": "Herramientas de jardín", "informatica_acessorios": "Accesorios de informática",
    "instrumentos_musicais": "Instrumentos musicales", "malas_acessorios": "Maletas y accesorios",
    "moveis_decoracao": "Muebles y decoración", "moveis_escritorio": "Muebles de oficina",
    "papelaria": "Papelería", "perfumaria": "Perfumería", "pet_shop": "Mascotas",
    "relogios_presentes": "Relojes y regalos", "telefonia": "Telefonía", "utilidades_domesticas": "Artículos del hogar",
}
MEDIOS = {"credit_card": "Tarjeta de crédito", "boleto": "Boleto bancario", "voucher": "Cupón", "debit_card": "Tarjeta débito"}
nombre_cat = lambda c: CATEGORIAS.get(c, str(c).replace("_", " ").capitalize())


def num(x, d=1):
    """Número con formato en español: 1.234,5"""
    return f"{x:,.{d}f}".translate(str.maketrans(",.", ".,"))


def pct(x, d=1):
    return f"{num(100 * x + 1e-9, d)} %"


@st.cache_resource
def cargar_modelos():
    return Modelos()


@st.cache_data
def cargar_prueba():
    d = pd.read_parquet(RAIZ / "datos" / "pedidos_prueba.parquet")
    for k in NOMBRES_MODELO:
        d[f"p_{k}"] = cargar_modelos().predecir(d, k)
    return d


mod = cargar_modelos()
meta = mod.meta
prueba = cargar_prueba()
MET = meta["metricas"]

st.html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@800&display=swap');
.block-container {padding-top: 4.6rem; max-width: 1280px}
h3 {font-size: 1.15rem !important; padding-top: 0 !important}
/* Encabezado */
.marca small {display: block; color: #b9c9ee; font-size: .82rem; margin-top: 4px}
.hero {background: linear-gradient(110deg, #010a21 30%, #0a1f9c 78%, #0a4ee4); color: #fff; border-radius: 18px; padding: 26px 32px; display: flex; flex-wrap: wrap; gap: 20px 40px; align-items: center; justify-content: space-between}
.marca {flex: 1 1 420px; min-width: 0; display: flex; gap: 18px; align-items: center} .marca img {width: 62px; flex: none}
.marca b {font: 800 2.2rem/1.15 'Plus Jakarta Sans', sans-serif; display: block} .marca b i {color: #8dd7d7; font-style: normal}
.marca span {color: #dce5f6; font-size: 1.05rem}
.cifras {display: flex; flex-wrap: wrap; gap: 16px 24px} .cifras div {border-left: 3px solid #8dd7d7; padding-left: 12px; color: #dce5f6; font-size: .9rem; line-height: 1.3}
.cifras b {display: block; color: #fff; font-size: 1.55rem; line-height: 1.15}
/* Pestañas como botones */
[role="tablist"] {gap: 8px !important; border: 0 !important; box-shadow: none !important; flex-wrap: wrap}
[role="tab"] {background: #fff !important; border: 1px solid #dce5f6 !important; border-radius: 999px !important; padding: 8px 20px !important; height: auto !important}
[role="tab"]:hover {border-color: #001647 !important}
[role="tab"][aria-selected="true"] {background: #001647 !important; border-color: #001647 !important}
[role="tab"][aria-selected="true"] * {color: #fff !important}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator, [role="tablist"]::before, [role="tablist"]::after, [role="tab"]::after, [data-testid="stTabs"] *:has(> [role="tablist"])::after, [data-testid="stTabs"] *:has(> [role="tablist"])::before {display: none !important}
[data-testid="stTabs"] *:has(> [role="tablist"]) {border-bottom: 0 !important; box-shadow: none !important}
/* Botones */
.stButton button, .stDownloadButton button, .stLinkButton a {font-weight: 600; min-height: 46px; transition: transform .12s, box-shadow .12s}
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {transform: translateY(-1px); box-shadow: 0 4px 12px rgba(20, 33, 61, .18)}
.stButton button[kind="primary"]:hover {background: #0a1f9c; border-color: #0a1f9c}
.stDownloadButton button {background: #0a4ee4; border-color: #0a4ee4; color: #fff} .stDownloadButton button:hover {background: #0a1f9c; border-color: #0a1f9c; color: #fff}
/* Tarjetas */
[class*="st-key-tarjeta"], [data-testid="stMetric"], [data-testid="stExpander"] details {background: #fff}
[data-testid="stMetric"] {border-left: 5px solid #0a4ee4 !important} [data-testid="stMetricValue"] {font-weight: 700}
.aviso {border-radius: 12px; padding: 14px 18px; font-size: 1.02rem} .aviso b {display: block; font-size: 1.2rem}
@media (max-width: 640px) {.hero {padding: 20px} .marca {flex-basis: 100%} [role="tab"] {padding: 6px 11px !important} [role="tab"] * {font-size: .84rem !important} .marca b {font-size: 1.7rem} .marca img {width: 46px !important}}
.alto {background: #d93a3a; color: #fff} .bajo {background: #e4f5f5; color: #0b5454; border: 1px solid #14a3a3}
@media (prefers-reduced-motion: reduce) {* {transition: none !important}}
</style>""")
LOGO = base64.b64encode(b'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="30" stroke="#6f8fe0" stroke-width="2"/>
<circle cx="32" cy="32" r="19" stroke="#6f8fe0" stroke-width="2"/><path d="M32 32L32 2A30 30 0 0 1 58 17Z" fill="#8dd7d7" opacity=".35"/><path d="M32 32L58 17" stroke="#8dd7d7" stroke-width="3" stroke-linecap="round"/>
<circle cx="32" cy="32" r="4" fill="#fff"/><circle cx="45" cy="13" r="4.5" fill="#8dd7d7"/></svg>''').decode()
st.html(f"""<div class="hero"><div class="marca"><img src="data:image/svg+xml;base64,{LOGO}" alt="">
<div><b>OLIST CRM <i>IA</i></b><span>Detecta a los clientes insatisfechos antes de que publiquen su queja</span><small>Proyecto académico de la CUN. No es un producto oficial de Olist.</small></div></div>
<div class="cifras"><div><b>{pct(MET['lightgbm']['captura10'], 0)}</b>de los insatisfechos,<br>contactando al 10 %</div>
<div><b>{num(MET['lightgbm']['captura10'] * 10)} veces</b>mejor que elegir<br>clientes al azar</div></div></div>""")
t_sim, t_lista, t_comp, t_info = st.tabs([
    ":material/tune: Simular un pedido", ":material/call: Lista de contacto", ":material/bar_chart: Comparar modelos", ":material/info: Sobre el proyecto"])

# --------------------------------------------------------------- simulador
BASE = dict(prometidos=23, espera=10, entregado=True, despachado=True, despacho_tarde=False, precio=90.0, flete=17.0,
            cuotas=2, articulos=1, vendedores=1, medio="credit_card", categoria="beleza_saude", estado="SP",
            distancia=430, peso=0.8, resenas=60, tasa=13)
ICONOS = {"Entregado a tiempo": ":material/check_circle:", "Vencido y sin entregar": ":material/schedule:",
          "Dividido entre dos vendedores": ":material/call_split:"}
CASOS = {
    "Entregado a tiempo": {},
    "Vencido y sin entregar": dict(entregado=False, espera=27, despacho_tarde=True),
    "Dividido entre dos vendedores": dict(articulos=2, vendedores=2, precio=180.0, flete=35.0),
}


def aplicar_caso(caso):
    st.session_state.caso = caso
    for k, v in {**BASE, **CASOS[caso]}.items():
        st.session_state[f"s_{k}"] = v


with t_sim:
    if "s_prometidos" not in st.session_state:
        aplicar_caso("Vencido y sin entregar")
    st.markdown("**Elige un caso y ajústalo**")
    for i, (col, caso) in enumerate(zip(st.columns(3), CASOS)):
        col.button(caso, key=f"caso_{i}", icon=ICONOS[caso], width="stretch", on_click=aplicar_caso, args=(caso,),
                   type="primary" if st.session_state.caso == caso else "secondary")
    izq, der = st.columns([1.1, 1], gap="large")
    with izq:
        with st.container(border=True, key="tarjeta_1"):
            st.subheader(":material/local_shipping: Entrega")
            entregado = st.toggle("El cliente ya recibió el pedido", key="s_entregado")
            a, b = st.columns(2)
            prometidos = a.slider("Días prometidos desde la compra", 3, 60, key="s_prometidos")
            espera = b.slider("Días que tardó en llegar" if entregado else "Días transcurridos desde la compra", 1, 80, key="s_espera")
            despachado = a.toggle("El vendedor ya despachó", key="s_despachado", disabled=entregado,
                                  help="Si el cliente ya recibió el pedido, se da por despachado.") or entregado
            tarde = b.toggle("El vendedor despachó tarde", key="s_despacho_tarde")
            dif = espera - prometidos
            if dif > 0:
                st.caption(f"{'Llegó' if entregado else 'Lleva'} {dif} {'día' if dif == 1 else 'días'} {'después de' if entregado else 'de retraso frente a'} la fecha prometida.")
            else:
                st.caption(f"{'Llegó' if entregado else 'Está'} {-dif} días antes de la fecha prometida." if dif else "Justo en la fecha prometida.")
        with st.container(border=True, key="tarjeta_2"):
            st.subheader(":material/shopping_bag: Pedido")
            a, b, c = st.columns(3)
            articulos = a.number_input("Artículos", 1, 20, key="s_articulos")
            vendedores = b.number_input("Vendedores distintos", 1, 5, key="s_vendedores")
            cuotas = c.number_input("Cuotas", 1, 24, key="s_cuotas")
            precio = a.number_input("Precio total (R$)", 1.0, 7000.0, step=10.0, key="s_precio")
            flete = b.number_input("Flete (R$)", 0.0, 500.0, step=5.0, key="s_flete")
            peso = c.number_input("Peso (kg)", 0.1, 60.0, step=0.5, key="s_peso")
            categoria = a.selectbox("Categoría", sorted(mod.pre.p["niveles"]["categoria"], key=nombre_cat), format_func=nombre_cat, key="s_categoria")
            medio = b.selectbox("Medio de pago", list(MEDIOS), format_func=MEDIOS.get, key="s_medio")
            estado = c.selectbox("Estado del cliente", [e for e in mod.pre.p["niveles"]["estado_cliente"] if e != "otras"], key="s_estado")
        with st.container(border=True, key="tarjeta_3"):
            st.subheader(":material/storefront: Vendedor")
            a, b, c = st.columns(3)
            distancia = a.slider("Distancia al cliente (km)", 0, 3500, step=10, key="s_distancia")
            resenas = b.slider("Reseñas previas", 0, 1800, key="s_resenas")
            tasa = c.slider("Insatisfechos previos (%)", 2, 60, key="s_tasa")

    if vendedores > articulos:
        der.warning("Hay más vendedores que artículos. Se calcula con un artículo por vendedor.")
        articulos = vendedores
    med = meta["medianas"]
    fila = pd.DataFrame([{**med, "precio_total": precio, "flete_total": flete, "n_articulos": articulos, "n_productos": vendedores,
                          "n_vendedores": vendedores, "cuotas": cuotas, "peso_kg": peso, "dias_vs_promesa": dif, "dias_espera": espera,
                          "dias_prometidos": prometidos, "distancia_km": distancia, "vendedor_resenas": resenas,
                          "vendedor_tasa_insatisfechos": tasa / 100, "entregado": int(entregado), "despachado": int(despachado),
                          "despacho_tarde": int(tarde), "categoria": categoria, "medio_pago": medio, "estado_cliente": estado}])[VARIABLES]
    p = {k: float(mod.predecir(fila, k)[0]) for k in NOMBRES_MODELO}
    with der, st.container(border=True, key="tarjeta_4"):
        st.subheader(":material/monitoring: Riesgo de insatisfacción")
        u, riesgo = MET["lightgbm"]["umbral"], p["lightgbm"]
        alerta = riesgo >= u
        f = go.Figure(go.Indicator(mode="gauge", value=100 * riesgo, gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100], ticksuffix=" %"), bar=dict(color="#d93a3a" if alerta else "#14a3a3", thickness=1),
            bgcolor="#eaf1fc", borderwidth=0, threshold=dict(line=dict(color="#001647", width=4), thickness=1, value=100 * u))))
        f.add_annotation(x=.5, y=.12, text=f"<b>{pct(riesgo, 0)}</b>", showarrow=False, font=dict(size=46, color="#001647"))
        f.update_layout(height=215, margin=dict(l=40, r=40, t=22, b=8), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(f, width="stretch", key="g_medidor", config={"displayModeBar": False})
        st.html(f'<div class="aviso {"alto" if alerta else "bajo"}"><b>{"En riesgo: contactar al cliente" if alerta else "Sin alerta"}</b>'
                f'{num(riesgo / meta["tasa_prueba"])} veces el riesgo promedio. {"Supera el" if alerta else "Está por debajo del"} umbral de {pct(u, 0)} (línea oscura).</div>')
        st.markdown("**Qué dice cada modelo**")
        orden = list(NOMBRES_MODELO)[::-1]
        f = go.Figure(go.Bar(x=[100 * p[k] for k in orden], y=[NOMBRES_MODELO[k] for k in orden], orientation="h",
                             marker_color=[COLORES[k] for k in orden], text=[pct(p[k], 0) for k in orden], textposition="outside", cliponaxis=False,
                             hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        f.update_layout(height=170, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=30, t=10, b=0), xaxis=dict(range=[0, 105], title="Riesgo estimado (%)"))
        st.plotly_chart(f, width="stretch", key="g_riesgo")
        st.markdown("**Qué explica este resultado**")
        s = mod.explicar(fila).iloc[0]
        s = s[s.abs().sort_values(ascending=False).index[:7]][::-1]
        f = go.Figure(go.Bar(x=s, y=[ETIQUETAS[v] for v in s.index], orientation="h", marker_color=["#d93a3a" if v > 0 else "#0a4ee4" for v in s],
                             hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        f.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=10, t=10, b=0), xaxis_title="Aporte al riesgo (log-odds, LightGBM)")
        st.plotly_chart(f, width="stretch", key="g_shap")
        st.caption("Rojo: sube el riesgo. Azul: lo baja. Es lo que pesa en el modelo, no una prueba de causa.")

# -------------------------------------------------------- lista de contacto
with t_lista:
    st.write(f"Los {num(len(prueba), 0)} pedidos de julio y agosto de 2018, ordenados por riesgo. Los modelos no los vieron al entrenar.")
    a, b = st.columns(2)
    k = a.selectbox("Modelo", ["lightgbm", "red", "logistica"], format_func=NOMBRES_MODELO.get)
    cap = b.slider("Capacidad: % de pedidos que se pueden contactar", 1, 50, 10)
    orden = prueba.sort_values(f"p_{k}", ascending=False, kind="stable")
    n = round(len(orden) * cap / 100)
    lista = orden.head(n)
    aciertos, total = int(lista.y.sum()), int(prueba.y.sum())
    m = st.columns(4)
    m[0].metric("Clientes por contactar", num(n, 0), border=True)
    m[1].metric("Insatisfechos alcanzados", f"{num(aciertos, 0)} de {num(total, 0)}", border=True)
    m[2].metric("Cobertura", pct(aciertos / total), border=True)
    m[3].metric("Frente a elegir al azar", f"{num(aciertos / total / (n / len(prueba)))} veces", border=True)
    with st.expander("Estimar el beneficio económico", icon=":material/payments:"):
        st.caption("Los tres valores son supuestos tuyos: los datos de Olist no dicen cuántos clientes se recuperan al contactarlos.")
        c = st.columns(3)
        costo = c[0].number_input("Costo por contacto (R$)", 0.0, 500.0, 5.0)
        valor = c[1].number_input("Valor de recuperar un cliente (R$)", 0.0, 5000.0, 140.0)
        exito = c[2].slider("Insatisfechos que se recuperan (%)", 0, 100, 20)
        neto = aciertos * exito / 100 * valor - n * costo
        st.metric("Beneficio neto estimado", f"R$ {num(neto, 0)}")
    vista = pd.DataFrame({
        "Pedido": lista.order_id.str[:8], "Encuesta": lista.corte.dt.date, "Riesgo": 100 * lista[f"p_{k}"],
        "Entregado": lista.entregado.astype(bool), "Días vs. promesa": lista.dias_vs_promesa.astype(int),
        "Artículos": lista.n_articulos, "Vendedores": lista.n_vendedores, "Precio (R$)": lista.precio_total,
        "Categoría": lista.categoria.map(nombre_cat), "Insatisfecho": lista.y.astype(bool)})
    st.dataframe(vista, hide_index=True, width="stretch", height=420, column_config={
        "Riesgo": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100),
        "Precio (R$)": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Descargar la lista (CSV)", vista.assign(Pedido=lista.order_id).to_csv(index=False).encode("utf-8-sig"),
                       "lista_contacto.csv", "text/csv", icon=":material/download:")

# ------------------------------------------------------------- comparación
with t_comp:
    st.write(f"Resultados en {num(len(prueba), 0)} pedidos posteriores al entrenamiento. Un modelo al azar tendría un PR-AUC de {num(meta['tasa_prueba'], 3)}.")
    st.dataframe(pd.DataFrame([{
        "Modelo": NOMBRES_MODELO[k], "PR-AUC": num(v["pr_auc"], 3), "IC 95 %": f"{num(v['pr_ic'][0], 3)} a {num(v['pr_ic'][1], 3)}",
        "ROC-AUC": num(v["roc_auc"], 3), "Precisión": num(v["precision"], 3), "Recall": num(v["recall"], 3), "F1": num(v["f1"], 3),
        "Brier (menos es mejor)": num(v["brier"], 3), "Captura al 10 %": pct(v["captura10"])} for k, v in MET.items()]), hide_index=True, width="stretch")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True, key="tarjeta_5"):
        curva = st.radio("Curva", ["Precisión y recall", "ROC"], horizontal=True)
        f = go.Figure()
        for k, c in meta["curvas"].items():
            x, y = (c["recall"], c["precision"]) if curva != "ROC" else (c["fpr"], c["tpr"])
            f.add_scatter(x=x, y=y, name=NOMBRES_MODELO[k], line=dict(color=COLORES[k], width=2))
        f.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1),
                        xaxis_title="Recall" if curva != "ROC" else "Falsos positivos", yaxis_title="Precisión" if curva != "ROC" else "Verdaderos positivos")
        st.plotly_chart(f, width="stretch", key="g_curva")
    with b, st.container(border=True, key="tarjeta_6"):
        st.markdown("**Variables más influyentes (LightGBM)**")
        i = list(meta["importancia"].items())[:10][::-1]
        f = go.Figure(go.Bar(x=[v for _, v in i], y=[ETIQUETAS[v] for v, _ in i], orientation="h", marker_color=COLORES["lightgbm"]))
        f.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Caída de PR-AUC al desordenar la variable")
        st.plotly_chart(f, width="stretch", key="g_imp")
    st.markdown("**Matriz de confusión según el umbral**")
    a, b = st.columns([1, 2])
    k = a.selectbox("Modelo ", ["lightgbm", "red", "logistica"], format_func=NOMBRES_MODELO.get)
    u = a.slider("Umbral (%)", 1, 90, round(100 * MET[k]["umbral"]), key=f"u_{k}") / 100
    z, y = prueba[f"p_{k}"] >= u, prueba.y == 1
    vp, fp, fn, vn = (z & y).sum(), (z & ~y).sum(), (~z & y).sum(), (~z & ~y).sum()
    b.dataframe(pd.DataFrame({"": ["Quedó insatisfecho", "Quedó satisfecho"], "Con alerta": [num(vp, 0), num(fp, 0)], "Sin alerta": [num(fn, 0), num(vn, 0)]}),
                hide_index=True, width="stretch")
    b.caption(f"Precisión: {pct(vp / max(vp + fp, 1))}. Recall: {pct(vp / (vp + fn))}.")

# ------------------------------------------------------------------- info
with t_info:
    q = meta["particion"]
    with st.container(border=True, key="tarjeta_7"):
        st.markdown(f"""
**Problema.** El {pct(meta['tasa_total'])} de los pedidos de Olist termina con 1 o 2 estrellas, y la empresa se entera cuando la queja ya está publicada.

**Datos.** Nueve tablas integradas en {num(sum(q.values()), 0)} pedidos y {len(VARIABLES)} variables, calculadas solo con lo que se sabía al iniciar el día de la encuesta.
Entrenamiento: {num(q['entrenamiento'], 0)} pedidos (hasta abril de 2018). Validación: {num(q['validacion'], 0)} (mayo y junio). Prueba: {num(q['prueba'], 0)} (julio y agosto).

**Modelos.** Regresión logística, LightGBM y una red neuronal con *embeddings* para las categorías.

**Limitaciones**
- El {pct(meta['grupos']['Entregado a tiempo']['proporcion_insatisfechos'], 0)} de los insatisfechos recibió su pedido a tiempo. En ese grupo el modelo acierta menos (ROC-AUC de {num(meta['grupos']['Entregado a tiempo']['roc_auc_lightgbm'], 2)}).
- Son datos de Brasil, de 2016 a 2018. Para otra empresa hay que reentrenar.
- El modelo no prueba que contactar al cliente lo recupere. Eso requiere un piloto.

**Referencia.** Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle.

Proyecto ACA N.° 1, Aprendizaje Automático. Especialización en Inteligencia Artificial, CUN. Docente: Hamilton Rivera Flor.
""")
    for nombre, url in ENLACES.items():
        if url:
            st.link_button(nombre, url, icon=":material/open_in_new:", type="primary")
