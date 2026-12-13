"""Colorful, animated NiceGUI front-end for the Used Car Price Predictor.

Run:  python nicegui_app.py      then open http://localhost:8080
Uses the same model + data code in src/ as the Streamlit version.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from nicegui import ui

from src import data_cleaning as dc
from src import model_training as mt
from src import prediction as pr
from src.formatting import inr, lakh

# ---------------------------------------------------------------- data / model
def load_bundle() -> dict:
    try:
        if mt.MODEL_PATH.exists():
            return mt.load()
    except Exception:
        pass
    df, source, _ = dc.load_dataset()
    bundle = mt.train(df, source)
    try:
        mt.save(bundle)
    except OSError:
        pass
    return bundle


BUNDLE = load_bundle()
DATA, SOURCE, REPORT = dc.load_dataset()
if "age" not in DATA.columns:
    DATA = DATA.assign(age=dc.CURRENT_YEAR - DATA["year"])
DATA = DATA.assign(price_lakh=DATA["selling_price"] / 1e5)

BRANDS = BUNDLE["brands"] + [pr.OTHER_BRAND]
YEARS = list(range(dc.CURRENT_YEAR, BUNDLE["year_min"] - 1, -1))
FUELS = BUNDLE["fuels"]

# ---------------------------------------------------------------- look & feel
PINK, VIOLET, CYAN, LIME, AMBER, RED = "#ff4ecd", "#8b5cf6", "#22d3ee", "#a3e635", "#fbbf24", "#f87171"
PALETTE = [PINK, VIOLET, CYAN, LIME, AMBER, "#fb923c", "#38bdf8"]

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
body {{ font-family: 'Poppins', sans-serif; color: #f8fafc; }}
.q-page-container, body {{
  background: linear-gradient(-45deg, #0f0c29, #302b63, #24243e, #1b0a3c, #0b3a53);
  background-size: 400% 400%; animation: bgmove 18s ease infinite; min-height: 100vh;
}}
@keyframes bgmove {{ 0%{{background-position:0% 50%}} 50%{{background-position:100% 50%}} 100%{{background-position:0% 50%}} }}
.glass {{ background: rgba(255,255,255,.08); backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,.18);
  border-radius: 22px; box-shadow: 0 8px 32px rgba(0,0,0,.35); transition: transform .3s, box-shadow .3s; }}
.glass:hover {{ transform: translateY(-6px); box-shadow: 0 14px 40px rgba(139,92,246,.45); }}
.glass-still {{ background: rgba(255,255,255,.08); backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,.18);
  border-radius: 22px; box-shadow: 0 8px 32px rgba(0,0,0,.35); }}
.grad-text {{ background: linear-gradient(90deg, {PINK}, {AMBER}, {CYAN}, {PINK}); background-size: 300% 100%;
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: shine 6s linear infinite; }}
@keyframes shine {{ to {{ background-position: 300% 0; }} }}
.float {{ animation: floaty 3.2s ease-in-out infinite; }}
@keyframes floaty {{ 0%,100%{{transform:translateY(0)}} 50%{{transform:translateY(-14px)}} }}
.drive {{ animation: drive 9s linear infinite; position: absolute; font-size: 38px; bottom: 6px; }}
@keyframes drive {{ from {{ left: -80px; }} to {{ left: 105%; }} }}
.pulse {{ animation: pulse 1.8s ease-in-out infinite; }}
@keyframes pulse {{ 0%,100%{{box-shadow:0 0 0 0 rgba(255,78,205,.6)}} 50%{{box-shadow:0 0 0 18px rgba(255,78,205,0)}} }}
.pop {{ animation: pop .6s cubic-bezier(.2,1.4,.4,1) both; }}
@keyframes pop {{ from {{ transform: scale(.6); opacity: 0 }} to {{ transform: scale(1); opacity: 1 }} }}
.slide-up {{ animation: slideup .7s ease both; }}
@keyframes slideup {{ from {{ transform: translateY(40px); opacity: 0 }} to {{ transform: translateY(0); opacity: 1 }} }}
.big-price {{ font-size: 3rem; font-weight: 800; }}
.nav-active {{ background: linear-gradient(90deg, {PINK}, {VIOLET}) !important; color: white !important; border-radius: 14px; }}
.q-field--outlined .q-field__control {{ border-radius: 14px; }}
"""

NAV = [("/", "Home", "home"), ("/predict", "Predict price", "auto_graph"), ("/deal", "Deal checker", "handshake"),
       ("/analytics", "Analytics", "insights"), ("/performance", "Model performance", "speed"),
       ("/features", "Feature importance", "tune")]


@contextmanager
def frame(active: str):
    ui.add_head_html('<meta name="viewport" content="width=device-width, initial-scale=1">')
    ui.add_css(CSS)
    ui.colors(primary=VIOLET, secondary=PINK, accent=CYAN)
    ui.dark_mode(True)
    with ui.header().classes("items-center justify-between px-6 py-3").style(
            "background: rgba(15,12,41,.75); backdrop-filter: blur(12px);"):
        ui.label("🚗 CarWorth").classes("text-2xl font-extrabold grad-text")
        with ui.row().classes("gap-1 max-md:hidden"):
            for path, name, icon in NAV:
                b = ui.button(name, icon=icon, on_click=lambda p=path: ui.navigate.to(p)).props("flat no-caps")
                if path == active:
                    b.classes("nav-active")
        with ui.button(icon="menu").props("flat round").classes("md:hidden"):
            with ui.menu():
                for path, name, icon in NAV:
                    ui.menu_item(name, lambda p=path: ui.navigate.to(p))
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 md:p-8 gap-6"):
        yield
        ui.label("Estimates are not guaranteed market prices.").classes("text-center text-xs opacity-60 w-full")


def demo_notice():
    if SOURCE != "real":
        with ui.row().classes("glass-still p-3 items-center gap-2 w-full").style("border-color:%s" % AMBER):
            ui.icon("info", color="amber")
            ui.label("Demo data in use: prices come from a synthetic sample, not the real market.").classes("text-sm")


def stat_card(title: str, value: str, sub: str = "", color: str = PINK, delay: float = 0):
    with ui.card().classes("glass slide-up flex-1 min-w-[190px] p-5").style(
            f"animation-delay:{delay}s; border-top: 4px solid {color}"):
        ui.label(title).classes("text-xs uppercase tracking-widest opacity-70")
        ui.label(value).classes("text-2xl font-extrabold").style(f"color:{color}")
        if sub:
            ui.label(sub).classes("text-xs opacity-70")
    return None


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.04)",
                      height=height, margin=dict(l=20, r=20, t=55, b=20), colorway=PALETTE,
                      font=dict(family="Poppins, sans-serif"), transition_duration=600)
    return fig


def range_chart(low, price, high, asking=None) -> go.Figure:
    fig = go.Figure()
    fig.add_shape(type="rect", x0=low, x1=high, y0=0.3, y1=0.7, fillcolor="rgba(139,92,246,.45)",
                  line=dict(color=VIOLET, width=2))
    fig.add_trace(go.Scatter(x=[low, price, high], y=[.5, .5, .5], mode="markers+text",
                             marker=dict(size=[14, 26, 14], color=[CYAN, PINK, CYAN], line=dict(color="white", width=2)),
                             text=[f"Low<br>{lakh(low)}", f"Estimate<br>{lakh(price)}", f"High<br>{lakh(high)}"],
                             textposition=["bottom center", "top center", "bottom center"], name="Estimate",
                             hovertext=[inr(low), inr(price), inr(high)], hoverinfo="text"))
    if asking is not None:
        fig.add_trace(go.Scatter(x=[asking], y=[.5], mode="markers+text", text=[f"Asking<br>{lakh(asking)}"],
                                 textposition="top center", name="Asking price",
                                 marker=dict(size=24, symbol="diamond", color=AMBER, line=dict(color="white", width=2))))
    xs = [low, high] + ([asking] if asking is not None else [])
    pad = (max(xs) - min(xs)) * 0.25 + 1
    fig.update_xaxes(range=[min(xs) - pad, max(xs) + pad], title="Price (₹)", showgrid=False)
    fig.update_yaxes(visible=False, range=[0, 1])
    fig.update_layout(showlegend=False, title="Estimated price range")
    return style_fig(fig, 320)


async def count_up(label: ui.label, target: float, steps: int = 35):
    """Animate a number from 0 up to the target price."""
    for i in range(1, steps + 1):
        label.text = inr(target * (1 - (1 - i / steps) ** 3))
        await asyncio.sleep(0.02)
    label.text = inr(target)


def vehicle_inputs(with_asking: bool = False):
    """Shared input form. Returns a dict of the input widgets."""
    w = {}
    with ui.card().classes("glass-still w-full p-6 gap-3"):
        with ui.row().classes("w-full gap-4"):
            w["brand"] = ui.select(BRANDS, value=BRANDS[0], label="Car brand", with_input=True) \
                .props("outlined rounded").classes("flex-1 min-w-[220px]")
            w["year"] = ui.select(YEARS, value=YEARS[min(4, len(YEARS) - 1)], label="Manufacturing year") \
                .props("outlined rounded").classes("flex-1 min-w-[220px]")
        with ui.row().classes("w-full gap-4 items-center"):
            w["fuel"] = ui.select(FUELS, value=FUELS[0], label="Fuel type") \
                .props("outlined rounded").classes("flex-1 min-w-[220px]")
            w["km"] = ui.number("Kilometres driven", value=50000, min=0, max=1_000_000, step=1000, format="%.0f") \
                .props("outlined rounded").classes("flex-1 min-w-[220px]")
        ui.slider(min=0, max=300000, step=1000).bind_value(w["km"], "value").props("label-always color=pink")
        if with_asking:
            w["asking"] = ui.number("Seller asking price (₹)", value=400000, min=0, max=100_000_000, step=5000,
                                    format="%.0f").props("outlined rounded").classes("w-full")
    return w


# ---------------------------------------------------------------- pages
@ui.page("/")
def home():
    with frame("/"):
        with ui.card().classes("glass-still w-full p-8 relative overflow-hidden").style("min-height:280px"):
            ui.label("Know what your car is really worth").classes("text-3xl md:text-5xl font-extrabold grad-text slide-up")
            ui.label("AI-powered used-car price estimates, a fair price range, and a deal checker "
                     "that tells you if an asking price is FAIR, HIGH or LOW.").classes("text-lg opacity-90 mt-3 max-w-2xl slide-up")
            with ui.row().classes("mt-6 gap-3"):
                ui.button("Predict price", icon="auto_graph", on_click=lambda: ui.navigate.to("/predict")) \
                    .props("rounded unelevated no-caps size=lg color=secondary").classes("pulse")
                ui.button("Check a deal", icon="handshake", on_click=lambda: ui.navigate.to("/deal")) \
                    .props("rounded outline no-caps size=lg color=accent")
            ui.label("🚗").classes("drive")
            ui.label("🚙").classes("drive").style("animation-delay:-4.5s")
        m = BUNDLE["metrics"]
        with ui.row().classes("w-full gap-4"):
            stat_card("Cars learned from", f"{BUNDLE['n_train']:,}", "training vehicles", PINK, 0.0)
            stat_card("Model accuracy (R²)", f"{m['r2']:.2f}", "on unseen cars", CYAN, 0.1)
            stat_card("Typical error", f"{m['median_ape']:.0%}", "median % of price", LIME, 0.2)
            stat_card("Range coverage", f"{BUNDLE['interval']['coverage']:.0%}", "actual price inside range", AMBER, 0.3)
        ui.label("How it works").classes("text-2xl font-bold mt-2")
        with ui.row().classes("w-full gap-4"):
            for i, (icon, t, d, c) in enumerate([
                    ("edit_note", "1. Enter details", "Brand, year, kilometres and fuel type.", PINK),
                    ("psychology", "2. Model compares", "A Random Forest compares with similar cars.", VIOLET),
                    ("paid", "3. Get a price range", "Estimate plus a calibrated low-high range.", CYAN)]):
                with ui.card().classes("glass flex-1 min-w-[220px] p-6 slide-up").style(f"animation-delay:{i * .15}s"):
                    ui.icon(icon, size="3rem").style(f"color:{c}").classes("float")
                    ui.label(t).classes("text-lg font-bold mt-2")
                    ui.label(d).classes("text-sm opacity-80")
        demo_notice()


@ui.page("/predict")
def predict_page():
    with frame("/predict"):
        ui.label("Predict car price").classes("text-3xl font-extrabold grad-text")
        ui.label("Tell us about the car to get a market estimate and a likely price range.").classes("opacity-80")
        demo_notice()
        w = vehicle_inputs()
        out = ui.column().classes("w-full gap-4")

        async def run():
            out.clear()
            try:
                res = pr.predict_price(BUNDLE, w["brand"].value, w["year"].value, w["km"].value, w["fuel"].value)
            except pr.InputError as e:
                ui.notify(str(e), type="negative", position="top")
                return
            with out:
                with ui.card().classes("glass-still w-full p-6 items-center pop").style(f"border:2px solid {PINK}"):
                    ui.label("Estimated resale price").classes("uppercase tracking-widest text-xs opacity-70")
                    big = ui.label("₹0").classes("big-price grad-text")
                    ui.label(f"Likely range: {inr(res['low'])}  to  {inr(res['high'])}").classes("opacity-90")
                with ui.row().classes("w-full gap-4"):
                    stat_card("Minimum", inr(res["low"]), lakh(res["low"]), CYAN, 0.1)
                    stat_card("Estimate", inr(res["price"]), lakh(res["price"]), PINK, 0.2)
                    stat_card("Maximum", inr(res["high"]), lakh(res["high"]), LIME, 0.3)
                for n in res["notes"]:
                    with ui.row().classes("glass-still p-3 gap-2 w-full items-center"):
                        ui.icon("warning", color="amber")
                        ui.label(n).classes("text-sm")
                with ui.card().classes("glass-still w-full p-4"):
                    ui.plotly(range_chart(res["low"], res["price"], res["high"])).classes("w-full")
                ui.label(f"The range is calibrated: on {BUNDLE['n_test']:,} cars the model never saw, the actual price fell "
                         f"inside it {res['coverage']:.0%} of the time. A given car can still fall outside.") \
                    .classes("text-sm opacity-70")
            ui.notify("Prediction ready!", type="positive", icon="celebration")
            await count_up(big, res["price"])

        ui.button("Predict price", icon="rocket_launch", on_click=run) \
            .props("rounded unelevated no-caps size=lg color=secondary").classes("w-full pulse")


@ui.page("/deal")
def deal_page():
    colors = {"FAIR": ("#22c55e", "check_circle", "Fair deal"), "HIGH": (RED, "trending_up", "Priced high"),
              "LOW": (AMBER, "trending_down", "Priced low")}
    with frame("/deal"):
        ui.label("Deal checker").classes("text-3xl font-extrabold grad-text")
        ui.label("Compare a seller's asking price with the estimated market range.").classes("opacity-80")
        demo_notice()
        w = vehicle_inputs(with_asking=True)
        out = ui.column().classes("w-full gap-4")

        def run():
            out.clear()
            try:
                res = pr.check_deal(BUNDLE, w["brand"].value, w["year"].value, w["km"].value, w["fuel"].value,
                                    w["asking"].value)
            except pr.InputError as e:
                ui.notify(str(e), type="negative", position="top")
                return
            color, icon, title = colors[res["verdict"]]
            direction = "above" if res["diff"] > 0 else "below"
            with out:
                with ui.card().classes("glass-still w-full p-6 items-center pop").style(f"border:3px solid {color}"):
                    ui.icon(icon, size="4rem").style(f"color:{color}").classes("float")
                    ui.label(f"{res['verdict']}: {title}").classes("text-3xl font-extrabold").style(f"color:{color}")
                    ui.label(res["explanation"]).classes("text-center opacity-90 max-w-3xl")
                with ui.row().classes("w-full gap-4"):
                    stat_card("Predicted price", inr(res["price"]), f"Range {lakh(res['low'])} to {lakh(res['high'])}", PINK, .1)
                    stat_card("Asking price", inr(res["asking"]), lakh(res["asking"]), AMBER, .2)
                    stat_card("Difference", inr(abs(res["diff"])), f"{abs(res['diff_pct']):.1f}% {direction} the estimate", color, .3)
                for n in res["notes"]:
                    with ui.row().classes("glass-still p-3 gap-2 w-full items-center"):
                        ui.icon("warning", color="amber")
                        ui.label(n).classes("text-sm")
                with ui.card().classes("glass-still w-full p-4"):
                    ui.plotly(range_chart(res["low"], res["price"], res["high"], res["asking"])).classes("w-full")
            ui.notify(f"Verdict: {res['verdict']}", type="positive" if res["verdict"] == "FAIR" else "warning")

        ui.button("Check deal", icon="fact_check", on_click=run) \
            .props("rounded unelevated no-caps size=lg color=secondary").classes("w-full pulse")


@ui.page("/analytics")
def analytics_page():
    df = DATA
    with frame("/analytics"):
        ui.label("Data analytics").classes("text-3xl font-extrabold grad-text")
        ui.label("How used-car prices vary across the data the model learns from.").classes("opacity-80")
        demo_notice()
        top = df["brand"].mode().iat[0]
        with ui.row().classes("w-full gap-4"):
            stat_card("Vehicles", f"{len(df):,}", f"{REPORT['rows_in'] - REPORT['rows_out']:,} removed in cleaning", PINK, 0)
            stat_card("Average price", lakh(df["selling_price"].mean()), "", CYAN, .1)
            stat_card("Minimum", lakh(df["selling_price"].min()), "", LIME, .2)
            stat_card("Maximum", lakh(df["selling_price"].max()), "", AMBER, .3)
            stat_card("Top brand", top, f"{(df['brand'] == top).sum():,} listings", VIOLET, .4)

        labels = {"price_lakh": "Selling price (₹ lakh)", "age": "Vehicle age (years)",
                  "km_driven": "Kilometres driven", "fuel": "Fuel type"}
        sample = df.sample(min(len(df), 3000), random_state=1)
        g = df.groupby("brand")["price_lakh"].agg(["mean", "count"]).query("count >= 5").nlargest(20, "mean").sort_values("mean")
        figs = {
            "Price vs age": px.scatter(sample, x="age", y="price_lakh", color="fuel", opacity=.7, labels=labels,
                                       hover_data=["brand", "year"], title="Price falls as cars age"),
            "Price vs km": px.scatter(sample, x="km_driven", y="price_lakh", color="fuel", opacity=.7, labels=labels,
                                      hover_data=["brand", "year"], title="Price vs kilometres driven"),
            "By brand": px.bar(g.reset_index(), x="mean", y="brand", orientation="h", color="mean",
                               color_continuous_scale=["#22d3ee", "#8b5cf6", "#ff4ecd"],
                               labels={"mean": "Average price (₹ lakh)", "brand": ""},
                               title="Average price by brand (top 20)"),
            "By fuel": px.box(df, x="fuel", y="price_lakh", color="fuel", labels=labels, title="Price by fuel type"),
            "Distribution": px.histogram(df, x="price_lakh", nbins=60, labels={"price_lakh": labels["price_lakh"]},
                                         title="Price distribution", color_discrete_sequence=[PINK]),
        }
        figs["By fuel"].update_layout(showlegend=False)
        with ui.card().classes("glass-still w-full p-4"):
            with ui.tabs().classes("w-full") as tabs:
                tab_objs = {name: ui.tab(name) for name in figs}
            with ui.tab_panels(tabs, value=next(iter(tab_objs.values()))).classes("w-full bg-transparent"):
                for name, fig in figs.items():
                    with ui.tab_panel(tab_objs[name]):
                        ui.plotly(style_fig(fig, 500 if name == "By brand" else 440)).classes("w-full")


@ui.page("/performance")
def performance_page():
    m, i, t = BUNDLE["metrics"], BUNDLE["interval"], BUNDLE["test_results"]
    with frame("/performance"):
        ui.label("Model performance").classes("text-3xl font-extrabold grad-text")
        ui.label(f"Scores measured on {BUNDLE['n_test']:,} test vehicles the model never saw.").classes("opacity-80")
        demo_notice()
        with ui.row().classes("w-full gap-4"):
            stat_card("MAE", inr(m["mae"]), "average miss", PINK, 0)
            stat_card("RMSE", inr(m["rmse"]), "penalises big misses", VIOLET, .1)
            stat_card("R² score", f"{m['r2']:.3f}", "1.0 is perfect", CYAN, .2)
            stat_card("Range coverage", f"{i['coverage']:.1%}", f"target {1 - i['alpha']:.0%}", LIME, .3)
        with ui.expansion("What do these metrics mean?", icon="help").classes("glass-still w-full"):
            ui.markdown("- **MAE:** on average the estimate is this many rupees from the real price.\n"
                        "- **RMSE:** like MAE, but big mistakes count more.\n"
                        "- **R²:** share of price differences the model explains (1.0 = all).\n"
                        "- **Range coverage:** how often the real price fell inside the min-max range.").classes("p-3")
        lim = float(max(t["actual"].max(), t["predicted"].max())) / 1e5
        fig = px.scatter(t.assign(a=t["actual"] / 1e5, p=t["predicted"] / 1e5), x="a", y="p", hover_data=["brand", "year"],
                         opacity=.65, color_discrete_sequence=[CYAN],
                         labels={"a": "Actual price (₹ lakh)", "p": "Predicted price (₹ lakh)"}, title="Actual vs predicted price")
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect", line=dict(color=PINK, dash="dash")))
        err = (t["predicted"] - t["actual"]) / 1e5
        with ui.card().classes("glass-still w-full p-4"):
            ui.plotly(style_fig(fig, 480)).classes("w-full")
        with ui.card().classes("glass-still w-full p-4"):
            ui.plotly(style_fig(px.histogram(err, nbins=50, color_discrete_sequence=[VIOLET],
                                             labels={"value": "Predicted minus actual (₹ lakh)"},
                                             title="Prediction errors").update_layout(showlegend=False), 380)).classes("w-full")
        head = t.head(25)
        rows = [{"brand": r.brand, "year": int(r.year), "km": f"{r.km_driven:,.0f}", "fuel": r.fuel,
                 "actual": inr(r.actual), "predicted": inr(r.predicted), "low": inr(r.low), "high": inr(r.high)}
                for r in head.itertuples()]
        cols = [{"name": c, "label": c.title(), "field": c, "align": "left"} for c in rows[0]]
        ui.label("Sample of test predictions").classes("text-xl font-bold")
        ui.table(columns=cols, rows=rows, row_key="brand").classes("glass-still w-full").props("dark flat dense")


@ui.page("/features")
def features_page():
    labels = {"brand": "Vehicle brand", "year": "Manufacturing year", "km_driven": "Kilometres driven", "fuel": "Fuel type"}
    imp = BUNDLE["importance"].assign(label=lambda d: d["feature"].map(labels)).sort_values("importance")
    with frame("/features"):
        ui.label("Feature importance").classes("text-3xl font-extrabold grad-text")
        ui.label("Which inputs the model relies on most.").classes("opacity-80")
        demo_notice()
        fig = px.bar(imp, x="importance", y="label", orientation="h", error_x="std", color="importance",
                     color_continuous_scale=["#22d3ee", "#8b5cf6", "#ff4ecd"],
                     labels={"importance": "Drop in R² when shuffled", "label": ""}, title="Permutation importance on test data")
        with ui.card().classes("glass-still w-full p-4"):
            ui.plotly(style_fig(fig, 360)).classes("w-full")
        top = imp.iloc[-1]
        ui.label(f"Shuffling {labels[top['feature']].lower()} hurts the model most (R² drops by {top['importance']:.2f}), "
                 "so it leans on that input the most.").classes("text-lg")
        ui.label("Importance describes the model, not the world: it does not prove a feature causes a higher or lower price.") \
            .classes("text-sm opacity-70")


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CarWorth - Used Car Price Predictor", port=8080, reload=False, favicon="🚗")
