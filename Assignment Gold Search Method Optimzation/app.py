import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import sympy as sp
import pandas as pd

st.set_page_config(
    page_title="Optimization Methods",
    page_icon="G",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #ffffff; }

section[data-testid="stSidebar"] {
    background-color: #f8f9fa !important;
    border-right: 1px solid #e0e0e0;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div { color: #1a1a1a !important; }

.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: #ffffff !important;
    border: 1.5px solid #d0d0d0 !important;
    color: #1a1a1a !important;
    border-radius: 8px !important;
    font-size: 0.92rem !important;
}
.stTextInput > div > div > input::placeholder { color: #aaaaaa !important; opacity: 1 !important; }
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: #c0392b !important;
    box-shadow: 0 0 0 2px rgba(192,57,43,0.15) !important;
}

.stButton > button {
    background: #c0392b !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.4rem !important;
    letter-spacing: 0.2px;
    transition: background 0.15s, transform 0.15s, box-shadow 0.15s !important;
    width: 100%;
}
.stButton > button p, .stButton > button span, .stButton > button div { color: #ffffff !important; }
.stButton > button:hover {
    background: #a93226 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(192,57,43,0.35) !important;
}
.stButton > button:active { transform: translateY(0) !important; }
.stRadio > div > label { color: #1a1a1a !important; }

.page-title {
    font-size: 2.8rem; font-weight: 700; color: #c0392b;
    text-align: center; letter-spacing: -0.4px; margin-bottom: 0.1rem;
}
.page-sub {
    text-align: center; color: #777; font-size: 0.88rem; margin-bottom: 1rem;
}
.method-title {
    font-size: 1.2rem; font-weight: 700; color: #c0392b; text-align: center;
    padding: 0.5rem 0 0.25rem 0; border-bottom: 2px solid #f0f0f0; margin-bottom: 0.7rem;
}
.method-sub { text-align: center; color: #999; font-size: 0.76rem; margin-bottom: 0.9rem; }
.metric-card {
    background: #fafafa; border: 1.5px solid #e8e8e8;
    border-radius: 10px; padding: 0.75rem 0.5rem; text-align: center;
}
.metric-label { color: #1a1a1a; font-size: 0.62rem; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 600; }
.metric-value { color: #c0392b; font-size: 1.1rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.sidebar-label {
    color: #1a1a1a !important; font-size: 0.72rem; text-transform: uppercase;
    letter-spacing: 1px; font-weight: 600; margin-bottom: 0.3rem; display: block;
}
.info-bar {
    background: #eaf4fb; border-left: 3px solid #2980b9; border-radius: 6px;
    padding: 0.55rem 0.85rem; color: #1a5276; font-size: 0.82rem; margin-bottom: 0.8rem;
}
.warn-bar {
    background: #fdf2f2; border-left: 3px solid #c0392b; border-radius: 6px;
    padding: 0.55rem 0.85rem; color: #922b21; font-size: 0.82rem; margin-bottom: 0.8rem;
}
.ok-bar {
    background: #eafaf1; border-left: 3px solid #27ae60; border-radius: 6px;
    padding: 0.55rem 0.85rem; color: #1e8449; font-size: 0.82rem; margin-bottom: 0.8rem;
}
.section-label {
    color: #1a1a1a; font-size: 0.68rem; text-transform: uppercase;
    letter-spacing: 1.2px; font-weight: 600; margin-bottom: 0.3rem;
}
.landing-card {
    background: #fafafa; border: 1.5px solid #e8e8e8; border-radius: 14px;
    padding: 2.5rem 1rem; text-align: center; color: #888; font-size: 0.95rem;
}

.method-chip {
    display: inline-block;
    padding: 0.35rem 1rem;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 2px solid transparent;
    cursor: pointer;
    transition: all 0.15s;
}
.chip-gs   { background:#eaf2fb; color:#2471a3; border-color:#2471a3; }
.chip-fib  { background:#fdf2f2; color:#c0392b; border-color:#c0392b; }
.chip-both { background:#fdfaf0; color:#d4ac0d; border-color:#d4ac0d; }
</style>
""", unsafe_allow_html=True)

BG   = "#ffffff"; AX   = "#fafafa"; GRID = "#eeeeee"
RED  = "#c0392b"; BLUE = "#2471a3"; GRN  = "#1e8449"; GOLD = "#d4ac0d"
TXT  = "#c0392b"; LTXT = "#c0392b"; R    = 0.618

METHOD_GS   = "Golden Section Search"
METHOD_FIB  = "Fibonacci Search Method"
METHOD_BOTH = "Both (Comparison Mode)"


def parse_function(expr_str):
    try:
        x = sp.Symbol("x")
        expr = sp.sympify(expr_str, locals={"x": x, "e": sp.E, "pi": sp.pi,
                                             "sin": sp.sin, "cos": sp.cos,
                                             "tan": sp.tan, "exp": sp.exp,
                                             "log": sp.log, "sqrt": sp.sqrt})
        free = expr.free_symbols - {x}
        if free:
            names = ", ".join(str(s) for s in sorted(free, key=str))
            return None, None, f"Unknown variable(s): {names}. Only f(x) is supported."
        f = sp.lambdify(x, expr, modules=["numpy"])
        f(0.5)
        return f, expr, None
    except Exception as err:
        return None, None, str(err)


def golden_section_search(f, xl, xu, n_steps, mode="maximize", tol=1e-3):
    sign = -1.0 if mode == "maximize" else 1.0
    def F(v): return sign * float(f(v))
    records = []
    d  = R * (xu - xl); x1 = xl + d; x2 = xu - d
    for i in range(1, n_steps + 1):
        fx1 = float(f(x1)); fx2 = float(f(x2))
        records.append({"Iteration": i, "xL": round(xl,6), "xU": round(xu,6),
                        "x1": round(x1,6), "x2": round(x2,6),
                        "f(x1)": round(fx1,6), "f(x2)": round(fx2,6),
                        "Interval": round(xu-xl,6)})
        if abs(xu-xl) <= tol: break
        if F(x1) < F(x2): xl=x2; x2=x1; d=R*(xu-xl); x1=xl+d
        else:              xu=x1; x1=x2; d=R*(xu-xl); x2=xu-d
    return records


def _build_fib(N):
    fib = [1, 1]
    while len(fib) < N + 1: fib.append(fib[-1]+fib[-2])
    return fib


def fibonacci_search(f, xl, xu, N, step_count, mode="maximize"):
    fib = _build_fib(N)
    records = []; xl_cur, xu_cur = xl, xu
    for k in range(1, step_count + 1):
        n = N - k
        if n < 1: break
        ratio = fib[n-1] / fib[n+1]
        x1 = xl_cur + (fib[n-1]/fib[n+1]) * (xu_cur-xl_cur)
        x2 = xl_cur + (fib[n]  /fib[n+1]) * (xu_cur-xl_cur)
        x1 = max(xl_cur, min(xu_cur, x1)); x2 = max(xl_cur, min(xu_cur, x2))
        fx1 = float(f(x1)); fx2 = float(f(x2))
        if mode == "maximize":
            cmp = ">" if fx1>fx2 else ("<" if fx1<fx2 else "=")
            dec = "Update L" if fx1<fx2 else "Update U"
        else:
            cmp = "<" if fx1<fx2 else (">" if fx1>fx2 else "=")
            dec = "Update U" if fx1<fx2 else "Update L"
        records.append({"k": k, "L*/L0": round(ratio,6),
                        "XL": round(xl_cur,6), "XU": round(xu_cur,6),
                        "X1": round(x1,6), "X2": round(x2,6),
                        "f(X1)": round(fx1,6), "f(X2)": round(fx2,6),
                        "f(X1)?f(X2)": cmp, "Decision": dec,
                        "Interval": round(xu_cur-xl_cur,6)})
        if mode == "maximize":
            if fx1<fx2: xl_cur=x1
            else:       xu_cur=x2
        else:
            if fx1<fx2: xu_cur=x2
            else:       xl_cur=x1
        if abs(xu_cur-xl_cur) <= 1e-10: break
    return records


def style_ax(ax):
    ax.set_facecolor(AX)
    for s in ["top","right"]:   ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color("#cccccc")
    ax.tick_params(axis="both", colors=LTXT, labelsize=9)
    for lbl in ax.get_xticklabels()+ax.get_yticklabels(): lbl.set_color(LTXT)
    ax.grid(True, color=GRID, lw=0.7, ls="--", alpha=0.8)


def plot_full_gs(f, xl_orig, xu_orig, records):
    span = xu_orig-xl_orig; margin = max(0.15*span,0.1)
    x_all = np.linspace(xl_orig-margin, xu_orig+margin, 800)
    try: y_all = np.array(f(x_all), dtype=float)
    except: return None
    fig, ax = plt.subplots(figsize=(6,3.5)); fig.patch.set_facecolor(BG); style_ax(ax)
    ax.plot(x_all, y_all, color=BLUE, lw=2.2, zorder=3)
    if records:
        last = records[-1]; xl_c=last["xL"]; xu_c=last["xU"]
        ax.fill_between(x_all, y_all, where=(x_all>=xl_c)&(x_all<=xu_c), alpha=0.12, color=RED, zorder=2)
        ax.axvline(xl_c, color=RED, lw=1.3, ls="--", alpha=0.7)
        ax.axvline(xu_c, color=RED, lw=1.3, ls="--", alpha=0.7)
        n = len(records)
        for idx, rec in enumerate(records):
            p = idx/max(n-1,1); a=0.2+0.8*p; sz=14+45*p; il=(idx==n-1)
            ax.scatter([rec["x1"]],[rec["f(x1)"]], color=RED, s=sz, alpha=a, zorder=6,
                       edgecolors=RED if il else "none", linewidths=1.5 if il else 0)
            ax.scatter([rec["x2"]],[rec["f(x2)"]], color=GRN, s=sz, alpha=a, zorder=6,
                       edgecolors=GRN if il else "none", linewidths=1.5 if il else 0)
        if n>1:
            ax.plot([r["x1"] for r in records],[r["f(x1)"] for r in records], color=RED, lw=0.9, alpha=0.25, zorder=5)
            ax.plot([r["x2"] for r in records],[r["f(x2)"] for r in records], color=GRN, lw=0.9, alpha=0.25, zorder=5)
        ax.annotate(f"x1={last['x1']:.3f}\nf={last['f(x1)']:.3f}", xy=(last["x1"],last["f(x1)"]),
                    xytext=(8,8), textcoords="offset points", fontsize=7.5, color=RED,
                    bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=RED,lw=0.8))
        ax.annotate(f"x2={last['x2']:.3f}\nf={last['f(x2)']:.3f}", xy=(last["x2"],last["f(x2)"]),
                    xytext=(8,-26), textcoords="offset points", fontsize=7.5, color=GRN,
                    bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=GRN,lw=0.8))
        bx=(xl_c+xu_c)/2; by=float(f(bx))
        ax.scatter([bx],[by], color=GOLD, s=120, marker="*", zorder=8)
    handles=[Line2D([0],[0],color=BLUE,lw=2,label="f(x)"),
             mpatches.Patch(color=RED,alpha=0.2,label="Interval"),
             plt.scatter([],[],color=RED,s=40,label="x1"),
             plt.scatter([],[],color=GRN,s=40,label="x2"),
             plt.scatter([],[],color=GOLD,s=60,marker="*",label="x*")]
    leg=ax.legend(handles=handles,fontsize=7.5,loc="upper right",facecolor="white",edgecolor="#ddd",framealpha=0.95)
    for t in leg.get_texts(): t.set_color(TXT)
    ax.set_xlabel("x",fontsize=9,color=LTXT); ax.set_ylabel("f(x)",fontsize=9,color=LTXT)
    ax.set_title("Full Function View",fontsize=10,color=TXT,fontweight="600",pad=8)
    fig.tight_layout(pad=1.0); return fig


def plot_zoomed_gs(f, records):
    if not records: return None
    last=records[-1]; xl_c=last["xL"]; xu_c=last["xU"]
    span=xu_c-xl_c; margin=max(0.25*span,1e-4)
    x_z=np.linspace(xl_c-margin,xu_c+margin,600)
    try: y_z=np.array(f(x_z),dtype=float)
    except: return None
    fig,ax=plt.subplots(figsize=(6,4.0)); fig.patch.set_facecolor(BG); style_ax(ax)
    ax.plot(x_z,y_z,color=BLUE,lw=2.2,zorder=3)
    ax.fill_between(x_z,y_z,where=(x_z>=xl_c)&(x_z<=xu_c),alpha=0.13,color=RED,zorder=2)
    ax.axvline(xl_c,color=RED,lw=1.5,ls="--",alpha=0.8); ax.axvline(xu_c,color=BLUE,lw=1.5,ls="--",alpha=0.8)
    x1=last["x1"]; fx1=last["f(x1)"]; x2=last["x2"]; fx2=last["f(x2)"]
    ax.scatter([x1],[fx1],color=RED,s=90,zorder=7,edgecolors="#8b0000",linewidths=1.5,label=f"x1={x1:.4f}")
    ax.scatter([x2],[fx2],color=GRN,s=90,zorder=7,edgecolors="#145a32",linewidths=1.5,label=f"x2={x2:.4f}")
    bx=(xl_c+xu_c)/2; by=float(f(bx))
    ax.scatter([bx],[by],color=GOLD,s=130,marker="*",zorder=8,label=f"x*={bx:.4f}")
    info=(f"  xL={xl_c:.5f}  xU={xu_c:.5f}\n"
          f"  x1={x1:.5f}  f(x1)={fx1:.5f}\n"
          f"  x2={x2:.5f}  f(x2)={fx2:.5f}\n"
          f"  x*={bx:.5f}  f(x*)={by:.5f}")
    ax.text(0.01,0.03,info,transform=ax.transAxes,fontsize=7.5,color="#222",va="bottom",
            bbox=dict(boxstyle="round,pad=0.4",fc="white",ec="#ccc",lw=0.8,alpha=0.92))
    ax.set_title(f"Zoom — Iteration {last['Iteration']}",fontsize=10,color=TXT,fontweight="600",pad=8)
    leg=ax.legend(fontsize=7.5,loc="upper right",facecolor="white",edgecolor="#ddd")
    for t in leg.get_texts(): t.set_color("#222")
    ax.set_xlabel("x",fontsize=9,color=LTXT); ax.set_ylabel("f(x)",fontsize=9,color=LTXT)
    fig.tight_layout(pad=1.0); return fig


def plot_convergence(records, itr_key, tol_val, figsize=(6,2.2)):
    iters=[r[itr_key] for r in records]; intervals=[r["Interval"] for r in records]
    fig,ax=plt.subplots(figsize=figsize); fig.patch.set_facecolor(BG); style_ax(ax)
    ax.plot(iters,intervals,color=BLUE,lw=2,marker="o",markersize=4,markerfacecolor=RED,zorder=4)
    ax.fill_between(iters,intervals,alpha=0.1,color=BLUE)
    if tol_val:
        ax.axhline(tol_val,color=RED,ls="--",lw=1.4,label=f"ε = {tol_val:.4f}")
        leg=ax.legend(fontsize=7.5,facecolor="white",edgecolor="#ddd")
        for t in leg.get_texts(): t.set_color(TXT)
    ax.set_xlabel("Iteration",fontsize=8.5,color=LTXT); ax.set_ylabel("Interval Width",fontsize=8.5,color=LTXT)
    ax.set_title("Convergence — Interval Shrinking",fontsize=9.5,color=TXT,fontweight="600",pad=7)
    fig.tight_layout(pad=0.9); return fig


def plot_full_fib(f, xl_orig, xu_orig, records):
    span=xu_orig-xl_orig; margin=max(0.15*span,0.1)
    x_all=np.linspace(xl_orig-margin,xu_orig+margin,800)
    try: y_all=np.array(f(x_all),dtype=float)
    except: return None
    fig,ax=plt.subplots(figsize=(6,3.5)); fig.patch.set_facecolor(BG); style_ax(ax)
    ax.plot(x_all,y_all,color=BLUE,lw=2.2,zorder=3)
    if records:
        last=records[-1]; xl_c=last["XL"]; xu_c=last["XU"]
        ax.fill_between(x_all,y_all,where=(x_all>=xl_c)&(x_all<=xu_c),alpha=0.12,color=RED,zorder=2)
        ax.axvline(xl_c,color=RED,lw=1.3,ls="--",alpha=0.7)
        ax.axvline(xu_c,color=RED,lw=1.3,ls="--",alpha=0.7)
        n=len(records)
        for idx,rec in enumerate(records):
            p=idx/max(n-1,1); a=0.2+0.8*p; sz=14+45*p; il=(idx==n-1)
            ax.scatter([rec["X1"]],[rec["f(X1)"]],color=RED,s=sz,alpha=a,zorder=6,
                       edgecolors=RED if il else "none",linewidths=1.5 if il else 0)
            ax.scatter([rec["X2"]],[rec["f(X2)"]],color=GRN,s=sz,alpha=a,zorder=6,
                       edgecolors=GRN if il else "none",linewidths=1.5 if il else 0)
        if n>1:
            ax.plot([r["X1"] for r in records],[r["f(X1)"] for r in records],color=RED,lw=0.9,alpha=0.25,zorder=5)
            ax.plot([r["X2"] for r in records],[r["f(X2)"] for r in records],color=GRN,lw=0.9,alpha=0.25,zorder=5)
        ax.annotate(f"X1={last['X1']:.3f}\nf={last['f(X1)']:.3f}",xy=(last["X1"],last["f(X1)"]),
                    xytext=(8,8),textcoords="offset points",fontsize=7.5,color=RED,
                    bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=RED,lw=0.8))
        ax.annotate(f"X2={last['X2']:.3f}\nf={last['f(X2)']:.3f}",xy=(last["X2"],last["f(X2)"]),
                    xytext=(8,-26),textcoords="offset points",fontsize=7.5,color=GRN,
                    bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=GRN,lw=0.8))
        bx=(xl_c+xu_c)/2; by=float(f(bx))
        ax.scatter([bx],[by],color=GOLD,s=120,marker="*",zorder=8)
    handles=[Line2D([0],[0],color=BLUE,lw=2,label="f(x)"),
             mpatches.Patch(color=RED,alpha=0.2,label="Interval"),
             plt.scatter([],[],color=RED,s=40,label="X1"),
             plt.scatter([],[],color=GRN,s=40,label="X2"),
             plt.scatter([],[],color=GOLD,s=60,marker="*",label="x*")]
    leg=ax.legend(handles=handles,fontsize=7.5,loc="upper right",facecolor="white",edgecolor="#ddd",framealpha=0.95)
    for t in leg.get_texts(): t.set_color(TXT)
    ax.set_xlabel("x",fontsize=9,color=LTXT); ax.set_ylabel("f(x)",fontsize=9,color=LTXT)
    ax.set_title("Full Function View",fontsize=10,color=TXT,fontweight="600",pad=8)
    fig.tight_layout(pad=1.0); return fig


def plot_zoomed_fib(f, records):
    if not records: return None
    last=records[-1]; xl_c=last["XL"]; xu_c=last["XU"]
    span=xu_c-xl_c; margin=max(0.25*span,1e-4)
    x_z=np.linspace(xl_c-margin,xu_c+margin,600)
    try: y_z=np.array(f(x_z),dtype=float)
    except: return None
    fig,ax=plt.subplots(figsize=(6,4.0)); fig.patch.set_facecolor(BG); style_ax(ax)
    ax.plot(x_z,y_z,color=BLUE,lw=2.2,zorder=3)
    ax.fill_between(x_z,y_z,where=(x_z>=xl_c)&(x_z<=xu_c),alpha=0.13,color=RED,zorder=2)
    ax.axvline(xl_c,color=RED,lw=1.5,ls="--",alpha=0.8); ax.axvline(xu_c,color=BLUE,lw=1.5,ls="--",alpha=0.8)
    x1=last["X1"]; fx1=last["f(X1)"]; x2=last["X2"]; fx2=last["f(X2)"]
    ax.scatter([x1],[fx1],color=RED,s=90,zorder=7,edgecolors="#8b0000",linewidths=1.5,label=f"X1={x1:.4f}")
    ax.scatter([x2],[fx2],color=GRN,s=90,zorder=7,edgecolors="#145a32",linewidths=1.5,label=f"X2={x2:.4f}")
    bx=(xl_c+xu_c)/2; by=float(f(bx))
    ax.scatter([bx],[by],color=GOLD,s=130,marker="*",zorder=8,label=f"x*={bx:.4f}")
    info=(f"  XL={xl_c:.5f}  XU={xu_c:.5f}\n"
          f"  X1={x1:.5f}  f(X1)={fx1:.5f}\n"
          f"  X2={x2:.5f}  f(X2)={fx2:.5f}\n"
          f"  x*={bx:.5f}  f(x*)={by:.5f}")
    ax.text(0.01,0.03,info,transform=ax.transAxes,fontsize=7.5,color="#222",va="bottom",
            bbox=dict(boxstyle="round,pad=0.4",fc="white",ec="#ccc",lw=0.8,alpha=0.92))
    ax.set_title(f"Zoom — Iteration {last['k']}",fontsize=10,color=TXT,fontweight="600",pad=8)
    leg=ax.legend(fontsize=7.5,loc="upper right",facecolor="white",edgecolor="#ddd")
    for t in leg.get_texts(): t.set_color("#222")
    ax.set_xlabel("x",fontsize=9,color=LTXT); ax.set_ylabel("f(x)",fontsize=9,color=LTXT)
    fig.tight_layout(pad=1.0); return fig


def render_gs_column(f_func, gs_records, xl_in, xu_in, epsilon, export_csv, show_plots=True, show_landing=False):
    st.markdown('<div class="method-title">Golden Section Search</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="method-sub">Fixed ratio R = {R}</div>', unsafe_allow_html=True)
    if not gs_records:
        if show_landing:
            st.markdown('<div class="landing-card">Enter a function above and press <strong>Check</strong> to begin.</div>', unsafe_allow_html=True)
        return
    last=gs_records[-1]; xl_c=last["xL"]; xu_c=last["xU"]
    best_x=(xl_c+xu_c)/2; best_fx=float(f_func(best_x))
    interval=xu_c-xl_c; converged=interval<=epsilon
    st.markdown('<div class="section-label">Current Estimates</div>', unsafe_allow_html=True)
    cols=st.columns(5)
    for col,(lbl,val) in zip(cols,[("x*",f"{best_x:.5f}"),("f(x*)",f"{best_fx:.5f}"),
                                    ("Iters",str(len(gs_records))),("|xU-xL|",f"{interval:.5f}"),
                                    ("Conv.","Yes" if converged else "No")]):
        with col:
            c="#27ae60" if (lbl=="Conv." and converged) else "#c0392b"
            st.markdown(f'<div class="metric-card"><div class="metric-label">{lbl}</div>'
                        f'<div class="metric-value" style="color:{c};">{val}</div></div>', unsafe_allow_html=True)
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    if converged:
        st.markdown(f'<div class="ok-bar">Converged in <strong>{len(gs_records)}</strong> iterations. x* = {best_x:.6f}, f(x*) = {best_fx:.6f}.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="info-bar">Iteration {len(gs_records)} — |xU-xL| = {interval:.6f} > ε = {epsilon}</div>', unsafe_allow_html=True)
    if show_plots:
        st.markdown('<div class="section-label">Full Function View</div>', unsafe_allow_html=True)
        fig=plot_full_gs(f_func,xl_in,xu_in,gs_records)
        if fig: st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown('<div class="section-label" style="margin-top:0.8rem;">Zoom-In</div>', unsafe_allow_html=True)
        fig=plot_zoomed_gs(f_func,gs_records)
        if fig: st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown('<div class="section-label" style="margin-top:0.8rem;">Convergence</div>', unsafe_allow_html=True)
        fig=plot_convergence(gs_records,"Iteration",epsilon);
        st.pyplot(fig,use_container_width=True); plt.close(fig)
    st.markdown('<div class="section-label" style="margin-top:0.8rem;">Iteration Table</div>', unsafe_allow_html=True)
    gs_df=pd.DataFrame(gs_records)
    st.dataframe(gs_df,use_container_width=True,height=min(60+len(gs_records)*38,340),hide_index=True)
    if export_csv:
        st.download_button("Download CSV",gs_df.to_csv(index=False).encode("utf-8"),
                           "golden_section_results.csv","text/csv",key="gs_csv")


def render_fib_column(f_func, fib_records, xl_in, xu_in, fib_N, epsilon, export_csv, show_landing=False, show_plots=True):
    st.markdown('<div class="method-title">Fibonacci Search</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="method-sub">N = {fib_N} iterations</div>', unsafe_allow_html=True)
    if not fib_records:
        if show_landing:
            st.markdown('<div class="landing-card">Enter a function above and press <strong>Check</strong> to begin.</div>', unsafe_allow_html=True)
        return
    last=fib_records[-1]; xl_c=last["XL"]; xu_c=last["XU"]
    best_x=(xl_c+xu_c)/2; best_fx=float(f_func(best_x))
    interval=last["Interval"]; converged=interval<=epsilon

    st.markdown('<div class="section-label">Current Estimates</div>', unsafe_allow_html=True)
    cols=st.columns(5)
    for col,(lbl,val) in zip(cols,[("x*",f"{best_x:.5f}"),("f(x*)",f"{best_fx:.5f}"),
                                    ("Iters",str(len(fib_records))),("N",str(fib_N)),
                                    ("Conv.","Yes" if converged else "No")]):
        with col:
            c="#27ae60" if (lbl=="Conv." and converged) else "#c0392b"
            st.markdown(
                f'<div style="background:#fafafa;border:1.5px solid #e8e8e8;border-radius:8px;'
                f'padding:0.45rem 0.25rem;text-align:center;">'
                f'<div style="color:#1a1a1a;font-size:0.55rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;">{lbl}</div>'
                f'<div style="color:{c};font-size:0.88rem;font-weight:700;margin-top:2px;">{val}</div>'
                f'</div>',
                unsafe_allow_html=True)
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    if converged:
        st.markdown(f'<div class="ok-bar">Converged in <strong>{len(fib_records)}</strong> iterations. x* = {best_x:.6f}, f(x*) = {best_fx:.6f}.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="info-bar">Iteration {len(fib_records)} — |XU-XL| = {interval:.6f} > ε = {epsilon}</div>', unsafe_allow_html=True)

    if show_plots:
        st.markdown('<div class="section-label">Full Function View</div>', unsafe_allow_html=True)
        fig=plot_full_fib(f_func,xl_in,xu_in,fib_records)
        if fig: st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown('<div class="section-label" style="margin-top:0.8rem;">Zoom-In</div>', unsafe_allow_html=True)
        fig=plot_zoomed_fib(f_func,fib_records)
        if fig: st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown('<div class="section-label" style="margin-top:0.8rem;">Convergence</div>', unsafe_allow_html=True)
        fig=plot_convergence(fib_records,"k",epsilon)
        st.pyplot(fig,use_container_width=True); plt.close(fig)

    st.markdown('<div class="section-label" style="margin-top:0.8rem;">Iteration Table</div>', unsafe_allow_html=True)
    dcols=["k","XL","XU","X1","X2","f(X1)","f(X2)","f(X1)?f(X2)","Decision"]
    fib_df_raw=pd.DataFrame(fib_records)
    fib_df=fib_df_raw[[c for c in dcols if c in fib_df_raw.columns]]
    st.dataframe(fib_df,use_container_width=True,height=min(60+len(fib_records)*38,340),hide_index=True)

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    st.markdown(
        f'<div style="background:#1c2833;border-left:3px solid #c0392b;border-radius:8px;'
        f'padding:0.85rem 1.1rem;font-size:0.9rem;line-height:2;">'
        f'<span style="color:#aab7c4;font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;">Final Answer</span><br>'
        f'<span style="color:#ffffff;"><b>x*</b> = {best_x:.6f}</span><br>'
        f'<span style="color:#ffffff;"><b>f(x*)</b> = {best_fx:.6f}</span></div>', unsafe_allow_html=True)
    if export_csv:
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        st.download_button("Download CSV",fib_df.to_csv(index=False).encode("utf-8"),
                           "fibonacci_search_results.csv","text/csv",key="fib_csv_col")


for k,v in [("func_str","4*sin(x)*(1+cos(x))"),("gs_records",[]),("gs_step_count",0),("gs_last_params",None),
             ("fib_records",[]),("fib_step_count",0),("fib_last_params",None),("method_sel",None),("has_run",False)]:
    if k not in st.session_state: st.session_state[k]=v

func_str = st.session_state.func_str
method   = st.session_state.method_sel

show_gs  = method in (METHOD_GS,  METHOD_BOTH)
show_fib = method in (METHOD_FIB, METHOD_BOTH)

with st.sidebar:
    st.markdown('<span class="sidebar-label" style="margin-top:0.5rem;display:block;">Interval</span>', unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1: xl_in=st.number_input("Xl",value=0.0,step=0.01,format="%.4f")
    with c2: xu_in=st.number_input("Xu",value=1.5708,step=0.01,format="%.4f",help="π/2 ≈ 1.5708")

    st.markdown('<span class="sidebar-label" style="margin-top:0.8rem;display:block;">Stopping Criterion</span>', unsafe_allow_html=True)
    epsilon=st.number_input("ε",value=0.001,format="%.4f",step=0.0001)

    st.markdown('<span class="sidebar-label" style="margin-top:0.8rem;display:block;">Objective</span>', unsafe_allow_html=True)
    mode=st.radio("mode",["maximize","minimize"],format_func=str.capitalize,horizontal=True,label_visibility="collapsed")

    st.markdown('<span class="sidebar-label" style="margin-top:0.8rem;display:block;">Export</span>', unsafe_allow_html=True)
    export_csv=st.checkbox("Enable CSV download",value=True)

    if show_gs:
        st.markdown("---")
        st.markdown('<div style="color:#888;font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.4rem;">Golden Section</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="color:#888;font-size:0.76rem;margin-bottom:0.4rem;">R = {R} (fixed)</div>', unsafe_allow_html=True)
        gs_back=st.button("-1 Iteration",key="gs_back")
        gs_step=st.button("+1 Iteration",key="gs_step")
        gs_rst =st.button("Reset",key="gs_reset")

    if show_fib:
        st.markdown("---")
        st.markdown('<div style="color:#888;font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.4rem;">Fibonacci Search</div>', unsafe_allow_html=True)
        st.markdown('<span class="sidebar-label">N — Iterations</span>', unsafe_allow_html=True)
        fib_N=int(st.number_input("N",min_value=3,max_value=50,value=6,step=1,label_visibility="collapsed"))
        fib_seq=_build_fib(fib_N)
        st.markdown(f'<div style="color:#888;font-size:0.74rem;margin-bottom:0.4rem;">F: {", ".join(str(v) for v in fib_seq[:fib_N+1])}</div>', unsafe_allow_html=True)
        fib_back=st.button("-1 Iteration",key="fib_back")
        fib_step=st.button("+1 Iteration",key="fib_step")
        fib_rst =st.button("Reset",key="fib_reset")
    else:
        fib_N=6; fib_back=False; fib_step=False; fib_rst=False

    if not show_gs: gs_back=gs_step=gs_rst=False


gs_params  = (func_str,xl_in,xu_in,mode,epsilon)
fib_params = (func_str,xl_in,xu_in,fib_N,mode,epsilon)
if st.session_state.gs_last_params  != gs_params:
    st.session_state.gs_records=[]; st.session_state.gs_step_count=0; st.session_state.gs_last_params=gs_params
if st.session_state.fib_last_params != fib_params:
    st.session_state.fib_records=[]; st.session_state.fib_step_count=0; st.session_state.fib_last_params=fib_params


st.markdown('<div class="page-title">Optimization Techniques</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Golden Section Search &nbsp;|&nbsp; Fibonacci Search Method</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

_, center_col, _ = st.columns([1,2,1])
with center_col:
    st.markdown('<div style="text-align:center;margin-bottom:1rem;"><span style="font-size:1.1rem;font-weight:700;color:#1a1a1a;">Objective Function f(x)</span></div>', unsafe_allow_html=True)
    main_func=st.text_input("f(x)",value="",placeholder="Enter the equation  e.g.  4*sin(x)*(1+cos(x))",
                             label_visibility="collapsed",key="main_func_input")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.78rem;font-weight:600;color:#555;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.5rem;">Select Optimization Method</div>', unsafe_allow_html=True)

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        gs_sel = st.button("Golden Section", key="sel_gs", use_container_width=True)
    with m_col2:
        fib_sel = st.button("Fibonacci Search", key="sel_fib", use_container_width=True)
    with m_col3:
        both_sel = st.button("Both Methods", key="sel_both", use_container_width=True)

    if gs_sel:   st.session_state.method_sel = METHOD_GS
    if fib_sel:  st.session_state.method_sel = METHOD_FIB
    if both_sel: st.session_state.method_sel = METHOD_BOTH

    method = st.session_state.method_sel

    if method is not None:
        if   method == METHOD_GS:   badge_html = '<span style="background:#eaf2fb;color:#2471a3;border:1.5px solid #2471a3;padding:0.25rem 0.9rem;border-radius:20px;font-size:0.78rem;font-weight:600;">Golden Section Search active</span>'
        elif method == METHOD_FIB:  badge_html = '<span style="background:#fdf2f2;color:#c0392b;border:1.5px solid #c0392b;padding:0.25rem 0.9rem;border-radius:20px;font-size:0.78rem;font-weight:600;">Fibonacci Search active</span>'
        else:                       badge_html = '<span style="background:#fdfaf0;color:#b7950b;border:1.5px solid #d4ac0d;padding:0.25rem 0.9rem;border-radius:20px;font-size:0.78rem;font-weight:600;">Comparison Mode active</span>'
        st.markdown(f'<div style="text-align:center;margin:0.6rem 0;">{badge_html}</div>', unsafe_allow_html=True)

    if method in (METHOD_FIB, METHOD_BOTH):
        n_lbl, n_inp = st.columns([1.5,1])
        with n_lbl:
            st.markdown('<div style="padding-top:0.55rem;font-size:0.88rem;font-weight:600;color:#1a1a1a;">N &nbsp;<span style="color:#888;font-weight:400;font-size:0.78rem;">(Fibonacci iterations)</span></div>', unsafe_allow_html=True)
        with n_inp:
            fib_N_c = int(st.number_input("N_c",min_value=3,max_value=50,value=fib_N,step=1,
                                           label_visibility="collapsed",key="fib_n_center"))
        fib_seq_c = _build_fib(fib_N_c)
        st.markdown(f'<div style="color:#aaa;font-size:0.73rem;margin-top:0.1rem;margin-bottom:0.3rem;">F: {", ".join(str(v) for v in fib_seq_c[:fib_N_c+1])}</div>', unsafe_allow_html=True)
        fib_N = fib_N_c

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    main_run=st.button("Check",key="main_run_btn",use_container_width=True)

    if main_run:
        if st.session_state.method_sel is None:
            st.markdown('<div class="warn-bar">Please select an optimization method first.</div>', unsafe_allow_html=True)
        elif not main_func.strip():
            st.markdown('<div class="warn-bar">Please enter an equation.</div>', unsafe_allow_html=True)
        else:
            f_tmp,_,err=parse_function(main_func)
            if err:
                st.markdown(f'<div class="warn-bar">Function error: {err}</div>', unsafe_allow_html=True)
            else:
                st.session_state.func_str=main_func
                st.session_state.has_run=True
                method_now=st.session_state.method_sel
                if method_now in (METHOD_GS, METHOD_BOTH):
                    st.session_state.gs_step_count=1
                    st.session_state.gs_last_params=(main_func,xl_in,xu_in,mode,epsilon)
                    st.session_state.gs_records=golden_section_search(f_tmp,xl_in,xu_in,1,mode,epsilon)
                if method_now in (METHOD_FIB, METHOD_BOTH):
                    st.session_state.fib_step_count=1
                    st.session_state.fib_last_params=(main_func,xl_in,xu_in,fib_N,mode,epsilon)
                    st.session_state.fib_records=fibonacci_search(f_tmp,xl_in,xu_in,fib_N,1,mode)

func_str=st.session_state.func_str
f_func,f_sym,f_err=parse_function(func_str)
if f_err:
    st.markdown(f'<div class="warn-bar">Function error: {f_err}</div>', unsafe_allow_html=True); st.stop()
if xl_in>=xu_in:
    st.markdown('<div class="warn-bar">Xl must be strictly less than Xu.</div>', unsafe_allow_html=True); st.stop()

if show_gs:
    if gs_rst:  st.session_state.gs_records=[]; st.session_state.gs_step_count=0
    if gs_back and st.session_state.gs_step_count>1:
        st.session_state.gs_step_count-=1
        st.session_state.gs_records=golden_section_search(f_func,xl_in,xu_in,st.session_state.gs_step_count,mode,epsilon)
    if gs_step:
        st.session_state.gs_step_count+=1
        st.session_state.gs_records=golden_section_search(f_func,xl_in,xu_in,st.session_state.gs_step_count,mode,epsilon)

if show_fib:
    if fib_rst:  st.session_state.fib_records=[]; st.session_state.fib_step_count=0
    if fib_back and st.session_state.fib_step_count>1:
        st.session_state.fib_step_count-=1
        st.session_state.fib_records=fibonacci_search(f_func,xl_in,xu_in,fib_N,st.session_state.fib_step_count,mode)
    if fib_step:
        sc=st.session_state.fib_step_count+1 if st.session_state.fib_step_count>0 else 1
        st.session_state.fib_step_count=sc
        st.session_state.fib_records=fibonacci_search(f_func,xl_in,xu_in,fib_N,sc,mode)

gs_records  = st.session_state.gs_records
fib_records = st.session_state.fib_records

st.markdown("<br>", unsafe_allow_html=True)

if not st.session_state.has_run or method is None:
    st.stop()

if method == METHOD_GS:
    if gs_records:
        render_gs_column(f_func,gs_records,xl_in,xu_in,epsilon,export_csv,show_plots=True,show_landing=False)

elif method == METHOD_FIB:
    if fib_records:
        render_fib_column(f_func,fib_records,xl_in,xu_in,fib_N,epsilon,export_csv,show_landing=False)

else:
    col_gs, div_col, col_fib = st.columns([1,0.03,1])
    with col_gs:
        render_gs_column(f_func,gs_records,xl_in,xu_in,epsilon,export_csv,show_plots=True,show_landing=True)
    with div_col:
        st.markdown('<div style="border-left:2px solid #f0f0f0;min-height:600px;margin:0 auto;"></div>', unsafe_allow_html=True)
    with col_fib:
        render_fib_column(f_func,fib_records,xl_in,xu_in,fib_N,epsilon,export_csv,show_landing=True)

    if gs_records and fib_records:
        st.markdown("<br>", unsafe_allow_html=True); st.divider()
        st.markdown('<div style="font-size:1.2rem;font-weight:700;color:#c0392b;text-align:center;padding:0.4rem 0 0.8rem 0;">Method Comparison</div>', unsafe_allow_html=True)

        gs_last=gs_records[-1]; fib_last=fib_records[-1]
        gs_xl=gs_last["xL"]; gs_xu=gs_last["xU"]
        gs_best=(gs_xl+gs_xu)/2; gs_fbest=float(f_func(gs_best))
        gs_itvl=gs_last["Interval"]; gs_conv=gs_itvl<=epsilon; gs_n=len(gs_records)
        fib_xl=fib_last["XL"]; fib_xu=fib_last["XU"]
        fib_best=(fib_xl+fib_xu)/2; fib_fbest=float(f_func(fib_best))
        fib_itvl=fib_last["Interval"]; fib_conv=fib_itvl<=epsilon; fib_n=len(fib_records)

        def _tick(b): return "Yes" if b else "No"
        def _badge(condition, label_true, label_false):
            if condition: return f'<span style="background:#eafaf1;color:#1e8449;border:1px solid #27ae60;padding:0.15rem 0.6rem;border-radius:12px;font-size:0.74rem;font-weight:600;">{label_true}</span>'
            return f'<span style="background:#fdf2f2;color:#c0392b;border:1px solid #c0392b;padding:0.15rem 0.6rem;border-radius:12px;font-size:0.74rem;font-weight:600;">{label_false}</span>'

        cmp_df=pd.DataFrame({
            "Property":["Iterations run","Final XL","Final XU","x* (midpoint)","f(x*)","Interval |XU−XL|","Converged (≤ ε)","Reduction ratio","Requires N upfront"],
            "Golden Section":[str(gs_n),f"{gs_xl:.6f}",f"{gs_xu:.6f}",f"{gs_best:.6f}",f"{gs_fbest:.6f}",f"{gs_itvl:.6f}",_tick(gs_conv),f"Fixed  R = {R}","No — adaptive"],
            "Fibonacci Search":[str(fib_n),f"{fib_xl:.6f}",f"{fib_xu:.6f}",f"{fib_best:.6f}",f"{fib_fbest:.6f}",f"{fib_itvl:.6f}",_tick(fib_conv),"Variable  F(n-k)/F(n-k+2)",f"Yes — N = {fib_N}"],
        })
        st.dataframe(cmp_df,use_container_width=True,hide_index=True,height=360)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        b_cols=st.columns(4)
        with b_cols[0]:
            winner_itr="GS" if gs_n<=fib_n else "Fib"
            st.markdown(f'<div style="background:#fafafa;border:1.5px solid #e8e8e8;border-radius:10px;padding:0.8rem;text-align:center;">'
                        f'<div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;color:#888;">Fewer Iterations</div>'
                        f'<div style="font-size:1.1rem;font-weight:700;color:{"#2471a3" if winner_itr=="GS" else "#c0392b"};margin-top:4px;">'
                        f'{"Golden Section" if winner_itr=="GS" else "Fibonacci"}</div>'
                        f'<div style="font-size:0.78rem;color:#888;">{gs_n} vs {fib_n}</div></div>', unsafe_allow_html=True)
        with b_cols[1]:
            winner_itvl="GS" if gs_itvl<=fib_itvl else "Fib"
            st.markdown(f'<div style="background:#fafafa;border:1.5px solid #e8e8e8;border-radius:10px;padding:0.8rem;text-align:center;">'
                        f'<div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;color:#888;">Smaller Interval</div>'
                        f'<div style="font-size:1.1rem;font-weight:700;color:{"#2471a3" if winner_itvl=="GS" else "#c0392b"};margin-top:4px;">'
                        f'{"Golden Section" if winner_itvl=="GS" else "Fibonacci"}</div>'
                        f'<div style="font-size:0.78rem;color:#888;">{gs_itvl:.5f} vs {fib_itvl:.5f}</div></div>', unsafe_allow_html=True)
        with b_cols[2]:
            st.markdown(f'<div style="background:#fafafa;border:1.5px solid #e8e8e8;border-radius:10px;padding:0.8rem;text-align:center;">'
                        f'<div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;color:#888;">GS Converged</div>'
                        f'<div style="font-size:1.1rem;font-weight:700;color:{"#27ae60" if gs_conv else "#c0392b"};margin-top:4px;">{"Yes" if gs_conv else "No"}</div></div>', unsafe_allow_html=True)
        with b_cols[3]:
            st.markdown(f'<div style="background:#fafafa;border:1.5px solid #e8e8e8;border-radius:10px;padding:0.8rem;text-align:center;">'
                        f'<div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;color:#888;">Fib Converged</div>'
                        f'<div style="font-size:1.1rem;font-weight:700;color:{"#27ae60" if fib_conv else "#c0392b"};margin-top:4px;">{"Yes" if fib_conv else "No"}</div></div>', unsafe_allow_html=True)

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

        delta=gs_itvl-fib_itvl
        if abs(delta)<1e-8:
            v=f'<div class="ok-bar">Both methods produced identical interval width <b>{gs_itvl:.6f}</b>. At N={fib_N}, Fibonacci ratios approximate φ ≈ {R}, matching Golden Section.</div>'
        elif fib_itvl<gs_itvl:
            v=f'<div class="ok-bar"><b>Fibonacci</b> achieved a smaller interval (<b>{fib_itvl:.6f}</b> vs {gs_itvl:.6f}) — optimal for fixed N={fib_N}.</div>'
        else:
            v=f'<div class="info-bar"><b>Golden Section</b> achieved a smaller interval (<b>{gs_itvl:.6f}</b> vs {fib_itvl:.6f}) at this step. Golden Section needs no upfront N and adapts automatically.</div>'
        st.markdown(v, unsafe_allow_html=True)
