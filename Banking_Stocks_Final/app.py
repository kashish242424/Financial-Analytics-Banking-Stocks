import numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
import statsmodels.api as sm
from pathlib import Path
from scipy.optimize import minimize
from statsmodels.tsa.stattools import coint
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="Banking Stocks Analytics", page_icon="📊", layout="wide")
DATA = Path(__file__).parent / "data"
BANKS = ["Jammu & Kashmir Bank", "State Bank of India", "Karnataka Bank",
         "Ujjivan Small Finance Bank", "IDBI Bank", "AU Small Finance Bank"]
TARGETS = ["ROA (%)", "ROE (%)", "NIM (%)"]
RF_RATE, COST = 0.065, 0.001

@st.cache_data
def load_prices():
    f = DATA / "Six_Bank_Algorithmic_Trading_Results.xlsx"
    names = pd.read_excel(f, "Data_Coverage")["Bank"].tolist()
    px_, combo = {}, {}
    for i, b in enumerate(names, 1):
        d = pd.read_excel(f, f"Bank_{i}_Backtest", parse_dates=["Date"]).set_index("Date")
        px_[b], combo[b] = d["Close"], d["Strategy_Return"]
    return pd.DataFrame(px_).sort_index(), pd.DataFrame(combo).sort_index()

@st.cache_data
def load_annual():
    raw = pd.read_excel(DATA / "Annual_Bank_Financial_Data.xlsx", header=None)
    h = raw.index[raw.eq("Fiscal Year").any(axis=1)][0]
    d = raw.loc[h + 1:].copy()
    d.columns = raw.loc[h].astype(str).str.strip()
    d = d.loc[:, d.columns.notna() & ~d.columns.duplicated()].dropna(subset=["Bank", "Fiscal Year"])
    d["Bank"] = d["Bank"].map(lambda x: next((b for b in BANKS if str(x).startswith(b)), str(x).strip()))
    for c in d.columns.difference(["Bank", "Fiscal Year", "Source Checked?", "Notes"]):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["Year"] = d["Fiscal Year"].str[2:6].astype(int) + 1
    return d

def note(text):
    st.info("**Interpretation:** " + text)

def perf(r):
    r = r.dropna()
    w = (1 + r).cumprod()
    cagr, vol = w.iloc[-1] ** (252 / len(r)) - 1, r.std() * np.sqrt(252)
    down = np.sqrt((np.minimum(r - RF_RATE / 252, 0) ** 2).mean() * 252)
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": (r.mean() * 252 - RF_RATE) / vol if vol else np.nan,
            "Sortino": (r.mean() * 252 - RF_RATE) / down if down else np.nan,
            "Max Drawdown": (w / w.cummax().clip(lower=1) - 1).min(), "VaR 95% (daily)": r.quantile(.05)}

def table(df, pct=()):
    fmt = {c: "{:.2%}" if c in pct else "{:.4f}" for c in df.select_dtypes("float").columns}
    st.dataframe(df.style.format(fmt, na_rep="-"), use_container_width=True)

PCT = ("CAGR", "Volatility", "Max Drawdown", "VaR 95% (daily)")
prices, combo = load_prices()
annual = load_annual()
rets = prices.pct_change(fill_method=None)

with st.sidebar:
    st.header("Bank slicer")
    everyone = st.checkbox("All banks", value=True)
    sel = BANKS if everyone else st.multiselect("Select banks", BANKS, default=BANKS[:3])
if not sel:
    st.warning("Please select at least one bank."); st.stop()

st.title("Banking Stocks Reliability in Trading Application of Analytics")
st.caption(f"{len(sel)} bank(s) selected | Daily prices {prices.index.min():%d %b %Y} to {prices.index.max():%d %b %Y}")
tabs = st.tabs(["As-Is", "Portfolio & Frontier", "ROA / ROE / NIM", "Short & Long Run",
                "Algo Trading", "Recommendation", "Saved outputs"])
stats = pd.DataFrame({b: perf(rets[b]) for b in sel}).T

with tabs[0]:
    st.plotly_chart(px.line(prices[sel] / prices[sel].bfill().iloc[0] * 100, title="Price performance (start = 100)"), use_container_width=True)
    table(stats, PCT)
    note(f"**{stats.CAGR.idxmax()}** has the highest CAGR ({stats.CAGR.max():.1%}); **{stats.Volatility.idxmin()}** is the least volatile "
         f"({stats.Volatility.min():.1%}); **{stats['Max Drawdown'].idxmin()}** suffered the deepest fall ({stats['Max Drawdown'].min():.1%}).")
    a = annual[annual.Bank.isin(sel)]
    metric = st.selectbox("Annual metric", [c for c in a.select_dtypes("number").columns if c != "Year"], index=4)
    st.plotly_chart(px.line(a, x="Fiscal Year", y=metric, color="Bank", markers=True), use_container_width=True)
    last = a.dropna(subset=[metric]).sort_values("Year").groupby("Bank")[metric].last()
    if len(last):
        note(f"Latest available {metric}: highest is **{last.idxmax()}** ({last.max():,.4f}), lowest is **{last.idxmin()}** ({last.min():,.4f}). "
             "Ratios are stored as decimals (0.01 = 1%). For GNPA, NNPA and cost-to-income, lower is better.")

with tabs[1]:
    r = rets[sel].dropna()
    if len(sel) < 2:
        st.warning("Select at least 2 banks for portfolio optimisation.")
    else:
        mu, cov, n = r.mean().values * 252, r.cov().values * 252, len(sel)
        vol = lambda w: np.sqrt(w @ cov @ w)
        def solve(obj, extra=()):
            return minimize(obj, np.ones(n) / n, method="SLSQP", bounds=[(0, 1)] * n,
                            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]).x
        wmin, wmax = solve(vol), solve(lambda w: -(w @ mu - RF_RATE) / vol(w))
        ports = {"Equal Weight": np.ones(n) / n, "Minimum Variance": wmin, "Maximum Sharpe": wmax}
        front = [solve(vol, ({"type": "eq", "fun": lambda w, t=t: w @ mu - t},)) for t in np.linspace(wmin @ mu, mu.max(), 50)]
        rand = np.random.default_rng(42).dirichlet(np.ones(n), 4000)
        rv = np.sqrt(np.einsum("ij,jk,ik->i", rand, cov, rand))
        fig = go.Figure(go.Scatter(x=rv, y=rand @ mu, mode="markers", name="Random portfolios",
                                   marker=dict(size=4, color=(rand @ mu - RF_RATE) / rv, colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe"))))
        fig.add_scatter(x=[vol(w) for w in front], y=[w @ mu for w in front], mode="lines", name="Efficient frontier", line=dict(color="red", width=3))
        for (name, w), sym in zip(ports.items(), ["circle", "diamond", "star"]):
            fig.add_scatter(x=[vol(w)], y=[w @ mu], mode="markers", name=name, marker=dict(size=15, symbol=sym))
        fig.update_layout(title="Efficient frontier (long-only)", xaxis_title="Annual volatility", yaxis_title="Annual return",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend=dict(orientation="h", y=-.2), height=600)
        st.plotly_chart(fig, use_container_width=True)
        weights = pd.DataFrame(ports, index=sel)
        table(weights, tuple(weights.columns))
        summary = pd.DataFrame({k: perf(r @ w) for k, w in ports.items()}).T
        table(summary, PCT)
        top = weights["Maximum Sharpe"].sort_values(ascending=False)
        note(f"The Maximum Sharpe portfolio puts most weight in **{top.index[0]}** ({top.iloc[0]:.0%}) with expected return {wmax @ mu:.1%} and risk {vol(wmax):.1%}. "
             f"Minimum Variance has the lowest risk ({vol(wmin):.1%}). Points below the red line are inefficient. Weights are based on past data (in-sample).")
        corr = r.corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", title="Correlation", color_continuous_scale="RdBu_r", zmin=-1, zmax=1), use_container_width=True)
        note(f"Average pairwise correlation is {corr.values[~np.eye(n, dtype=bool)].mean():.2f}. Lower correlation gives more diversification.")
    st.subheader("Impact of economic events (equal weight)")
    events = {"Russia-Ukraine war": "2022-02-24", "RBI off-cycle rate hike": "2022-05-04", "Adani-Hindenburg report": "2023-01-25",
              "General election result": "2024-06-04", "RBI repo rate cut": "2025-02-07"}
    eq, rows = rets[sel].mean(axis=1), []
    for name, date in events.items():
        i = eq.index.searchsorted(pd.Timestamp(date))
        if 5 <= i < len(eq) - 5:
            rows.append({"Event": name, "Date": date, "5 days before": (1 + eq.iloc[i-5:i]).prod() - 1, "Event day + 4": (1 + eq.iloc[i:i+5]).prod() - 1})
    ev = pd.DataFrame(rows).set_index("Event")
    table(ev, ("5 days before", "Event day + 4"))
    note(f"The weakest post-event window was **{ev['Event day + 4'].idxmin()}** ({ev['Event day + 4'].min():.1%}). These are raw returns, so they show association, not proven cause.")

with tabs[2]:
    target = st.radio("Dependent variable", TARGETS, horizontal=True)
    drop_np = st.checkbox("Exclude Net Profit (it is part of the ROA/ROE formula)", value=False)
    train_banks = sel if len(sel) >= 3 else BANKS
    if len(sel) < 3:
        st.caption("Fewer than 3 banks give too few rows, so models train on all 6 banks and show predictions for your selection.")
    d = annual[annual.Bank.isin(train_banks)].dropna(subset=[target]).sort_values("Year")
    X_cols = [c for c in d.select_dtypes("number").columns if c not in TARGETS + ["Year"] and d[c].notna().mean() >= .5]
    if drop_np: X_cols = [c for c in X_cols if not c.startswith("Net Profit")]
    years = sorted(d.Year.unique())
    cut = years[-2]
    tr, te = d[d.Year < cut], d[d.Year >= cut]
    models = {"Linear Regression": LinearRegression(), "Ridge": Ridge(alpha=1.0),
              "Decision Tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=3, random_state=42),
              "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)}
    build = lambda m: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), m)
    res, fitted = [], {}
    for name, m in models.items():
        cv = []
        for y in sorted(tr.Year.unique())[-3:]:
            a_, b_ = tr[tr.Year < y], tr[tr.Year == y]
            cv.append(mean_squared_error(b_[target], build(m).fit(a_[X_cols], a_[target]).predict(b_[X_cols])) ** .5)
        fitted[name] = build(m).fit(tr[X_cols], tr[target])
        p = fitted[name].predict(te[X_cols])
        res.append({"Model": name, "CV RMSE (train)": np.mean(cv), "Test RMSE": mean_squared_error(te[target], p) ** .5,
                    "Test MAE": mean_absolute_error(te[target], p), "Test R2": r2_score(te[target], p)})
    res = pd.DataFrame(res).set_index("Model")
    table(res)
    best = res["CV RMSE (train)"].idxmin()
    imp = permutation_importance(fitted[best], te[X_cols], te[target], n_repeats=20, random_state=42, scoring="neg_root_mean_squared_error")
    imp = pd.Series(imp.importances_mean, index=X_cols).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title=f"Variable importance: {best}"), use_container_width=True)
    out = te[["Bank", "Fiscal Year", target]].assign(Predicted=fitted[best].predict(te[X_cols]))
    table(out[out.Bank.isin(sel)].set_index("Bank"))
    r2 = res.loc[best, "Test R2"]
    note(f"For **{target}**, **{best}** is selected (lowest cross-validation RMSE on training years). Test R² = {r2:.2f}: "
         + ("the model does worse than predicting the average, so do not rely on its forecasts." if r2 < 0 else f"it explains about {r2:.0%} of test variation.")
         + f" Most influential variable on test data: **{imp.index[-1]}**. The sample is small ({len(d)} rows) and predictors are same-year, so this shows association, not a future forecast.")
    ols = sm.OLS(d[target], sm.add_constant(pd.DataFrame(StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d[X_cols])), columns=X_cols, index=d.index))).fit()
    with st.expander("OLS coefficients (standardised X, full sample)"):
        table(pd.DataFrame({"Coefficient": ols.params, "p-value": ols.pvalues}))
        st.caption(f"Adjusted R² = {ols.rsquared_adj:.3f}. Many predictors are correlated, so read individual p-values with caution.")

with tabs[3]:
    bank = st.selectbox("Bank", sel, key="dlm")
    fac = pd.read_excel(DATA / "DLM_Banking_Stocks_Results.xlsx", "Daily_Return_Data", parse_dates=["Date"]).set_index("Date")
    fac = fac[["NIFTY50", "USDINR", "CRUDE", "INDIAVIX"]]
    L = st.slider("Maximum lag (days)", 0, 5, 2)
    X = pd.concat({f"{c}_lag{k}": fac[c].shift(k) for c in fac for k in range(L + 1)}, axis=1)
    d = X.join(rets[bank].rename("y"), how="inner").dropna()
    m = sm.OLS(d.y, sm.add_constant(d[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    st.subheader("Short run: distributed lag model on daily returns")
    co = pd.DataFrame({"Coefficient": m.params, "p-value": m.pvalues})
    table(co)
    cum = pd.Series({c: m.params[[f"{c}_lag{k}" for k in range(L + 1)]].sum() for c in fac})
    st.plotly_chart(px.bar(cum, title="Cumulative effect (sum of lags)"), use_container_width=True)
    sig = [i for i in co.index if i != "const" and co.loc[i, "p-value"] < .05]
    note(f"R² = {m.rsquared:.2f}. Significant at 5%: **{', '.join(sig) or 'none'}**. Same-day (lag0) effects explain co-movement; only lagged terms can help prediction.")
    st.subheader("Long run: Engle-Granger cointegration (log prices)")
    rows = []
    for other in [b for b in BANKS if b != bank and b in (sel if len(sel) > 1 else BANKS)]:
        p = np.log(prices[[bank, other]].dropna())
        pv = coint(p[bank], p[other])[1]
        rows.append({"Pair bank": other, "p-value": pv, "Long-run link (5%)": "Yes" if pv < .05 else "No"})
    cg = pd.DataFrame(rows).set_index("Pair bank")
    table(cg)
    linked = cg.index[cg["p-value"] < .05].tolist()
    note(f"**{bank}** " + (f"shows a long-run equilibrium relation with {', '.join(linked)}." if linked else "shows no significant long-run relation with the compared banks, so their prices can drift apart."))

with tabs[4]:
    bank = st.selectbox("Bank", sel, key="algo")
    p = prices[bank].dropna(); r = p.pct_change()
    delta = p.diff()
    rsi = 100 - 100 / (1 + delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean() / (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean())
    macd = p.ewm(span=12, adjust=False).mean() - p.ewm(span=26, adjust=False).mean()
    signals = {"MA 20/50 crossover": (p.rolling(20).mean() > p.rolling(50).mean()).astype(float),
               "MACD": (macd > macd.ewm(span=9, adjust=False).mean()).astype(float),
               "RSI 30/70": pd.Series(np.where(rsi < 30, 1, np.where(rsi > 70, 0, np.nan)), index=p.index).ffill().fillna(0)}
    S = {"Buy & Hold": r}
    for name, s in signals.items():
        pos = s.shift(1).fillna(0)
        S[name] = pos * r - COST * pos.diff().abs().fillna(0)
    S["Combined (MA-MACD-RSI-Volume)"] = combo[bank]
    S = pd.DataFrame(S).dropna()
    k = int(len(S) * .7)
    train = pd.DataFrame({c: perf(S[c].iloc[:k]) for c in S}).T
    test = pd.DataFrame({c: perf(S[c].iloc[k:]) for c in S}).T
    st.plotly_chart(px.line((1 + S).cumprod(), title="Backtest: growth of ₹1"), use_container_width=True)
    st.markdown("**Training period (first 70%)**"); table(train, PCT)
    st.markdown("**Test period (last 30%)**"); table(test, PCT)
    best = train.Sharpe.idxmax()
    note(f"Best strategy chosen on training data: **{best}**. On unseen test data its Sharpe is {test.loc[best, 'Sharpe']:.2f} against {test.loc['Buy & Hold', 'Sharpe']:.2f} for Buy & Hold, so it "
         + ("held up." if test.loc[best, "Sharpe"] > test.loc["Buy & Hold", "Sharpe"] else "did not beat Buy & Hold out of sample.")
         + " Signals are executed next day; 0.1% cost per position change (saved Combined results use their own notebook cost). Market impact is not modelled.")

with tabs[5]:
    latest = annual.sort_values("Year").groupby("Bank")[["ROA (%)", "GNPA (%)"]].last()
    score = stats[["Sharpe", "Max Drawdown"]].join(latest)
    score["Score"] = (score[["Sharpe", "Max Drawdown", "ROA (%)"]].rank(pct=True).sum(axis=1) + score["GNPA (%)"].rank(pct=True, ascending=False)) / 4
    score = score.sort_values("Score", ascending=False)
    table(score, ("Max Drawdown", "ROA (%)", "GNPA (%)"))
    note(f"On an equal-weighted score of Sharpe, drawdown, latest ROA and latest GNPA, **{score.index[0]}** ranks first among the selected banks. This is an academic screening, not investment advice.")
    st.subheader("Difficulties and how they were handled")
    st.markdown("""
- Annual data is small: used simple models, time-based split and cross-validation.
- Missing values: predictors with under 50% data are dropped; the rest use training-set median.
- Look-ahead bias in trading: signals are shifted one day and strategy is chosen on training data only.
- Price series in this dashboard starts after the indicator warm-up period of the saved backtest.""")
    st.subheader("References")
    st.markdown("Price data: Yahoo Finance tickers as listed in the trading workbook. Annual data: project workbook. Methods: Markowitz mean-variance, OLS with Newey-West errors, Engle-Granger cointegration.")

with tabs[6]:
    f = st.selectbox("Workbook", sorted(x.name for x in DATA.glob("*.xlsx")))
    sh = st.selectbox("Sheet", pd.ExcelFile(DATA / f).sheet_names)
    d = pd.read_excel(DATA / f, sh)
    if "Bank" in d: d = d[d.Bank.astype(str).map(lambda x: any(x.startswith(b) for b in sel))]
    st.dataframe(d, use_container_width=True)
    st.download_button("Download CSV", d.to_csv(index=False), f"{sh}.csv", "text/csv")
