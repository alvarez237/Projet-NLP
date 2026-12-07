"""Graphiques Plotly de l'interface (Exigence 6 : visualisation et interprétation)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import labels

# palette catégorielle validée (ordre fixe, jamais recyclé)
# une seule teinte (le vert de l'interface) déclinée en valeurs, plus des gris chauds
SERIES = ["#1e4d45", "#6f9488", "#b9c9c2", "#3f6b60", "#93ada4", "#8c8577", "#c9bfae", "#5b605c"]
OTHER = "#c9bfae"
INK, INK2, GRID = "#25221d", "#5d574c", "#e4dccb"
FONT = dict(family="Source Sans 3, Segoe UI, sans-serif", size=13, color=INK)


def _layout(fig, title=None, h=380):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)) if title else None,
                      height=h, margin=dict(l=10, r=10, t=50 if title else 10, b=10),
                      font=FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.15), hoverlabel=dict(bgcolor="#fffdf8"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def radar(expls):
    """Score par critère pour chacun des livres recommandés."""
    fig = go.Figure()
    cats = list(expls[0]["criteria"].keys())
    if len(cats) < 3:          # un radar à 1 ou 2 axes ne se lit pas : barres groupées
        for n, e in enumerate(expls):
            fig.add_trace(go.Bar(x=cats, y=[e["criteria"][c] for c in cats], name=f"{n + 1}. {e['title'][:40]}",
                                 marker=dict(color=SERIES[n], line=dict(color="white", width=2)),
                                 hovertemplate="%{x} : %{y:.2f}<extra></extra>"))
        fig.update_yaxes(range=[0, 1.05])
        fig.update_layout(barmode="group")
        return _layout(fig, "Affinité par critère (0 à 1)", 460)
    for n, e in enumerate(expls):
        vals = [e["criteria"][c] for c in cats]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], name=f"{n + 1}. {e['title'][:40]}",
                                      line=dict(color=SERIES[n], width=2), fill="toself", opacity=0.55,
                                      hovertemplate="%{theta} : %{r:.2f}<extra>" + e["title"][:40] + "</extra>"))
    fig.update_layout(polar=dict(domain=dict(x=[0.18, 0.82], y=[0.05, 0.95]), radialaxis=dict(range=[0, 1], gridcolor=GRID, tickvals=[0.5, 1], tickfont=dict(color=INK2, size=11)),
                                 angularaxis=dict(gridcolor=GRID), bgcolor="rgba(0,0,0,0)"))
    fig = _layout(fig, "Affinité par critère (0 à 1)", 460)
    fig.update_layout(margin=dict(l=70, r=70, t=60, b=10))
    return fig


def contributions(expls):
    """Barres empilées : part de chaque critère dans le score sémantique."""
    cats = list(expls[0]["contrib"].keys())
    titles = [f"{n + 1}. {e['title'][:32]}" for n, e in enumerate(expls)]
    fig = go.Figure()
    for j, c in enumerate(cats):
        fig.add_trace(go.Bar(y=titles, x=[e["contrib"][c] for e in expls], name=c, orientation="h",
                             marker=dict(color=SERIES[j % len(SERIES)] if j < len(SERIES) else OTHER,
                                         line=dict(color="white", width=2)),
                             hovertemplate=c + " : %{x:.3f}<extra></extra>"))
    fig.update_layout(barmode="stack", yaxis=dict(autorange="reversed"))
    fig.update_xaxes(title="contribution au score (w·s / Σw)")
    fig = _layout(fig, "Score de couverture : part de chaque bloc", 460)
    fig.update_layout(legend=dict(orientation="h", y=-0.28, yanchor="top", x=0), margin=dict(t=50, b=10))
    return fig


def genre_bars(by_genre: pd.DataFrame, user_genres):
    df = by_genre.sort_values("score")
    colors = [SERIES[0] if g in user_genres else OTHER for g in df["genre"]]
    fig = go.Figure(go.Bar(x=df["score"], y=df["genre_fr"], orientation="h",
                           marker=dict(color=colors, line=dict(color="white", width=2)),
                           text=[f"{v:.2f}" for v in df["score"]], textposition="outside",
                           textfont=dict(color=INK2), hovertemplate="%{y} : %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.15], title="moyenne des 5 meilleurs scores du genre")
    return _layout(fig, "Affinité par genre (en vert : vos genres)", 420)


def theme_heatmap(rec, result, expls):
    det = result["detail"].get("themes", {})
    if not det:
        return None
    rows = [labels.fr(labels.THEMES, t) if t in labels.THEMES else t for t in det]
    z = np.array([[v[e["book_idx"]] for e in expls] for v in det.values()])
    cols = [f"{n + 1}. {e['title'][:25]}" for n, e in enumerate(expls)]
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=rows, zmin=0, zmax=1,
                               colorscale=[[0, "#f6f1e7"], [1, "#1e4d45"]], xgap=2, ygap=2,
                               texttemplate="%{z:.2f}",
                               hovertemplate="%{y} / %{x} : %{z:.2f}<extra></extra>"))
    return _layout(fig, "Couverture de vos thèmes (rang centile du livre)", 120 + 45 * len(rows))


def map_regions(rec) -> list[dict]:
    """Nom de chaque région de la carte : genre dominant + thème le plus caractéristique.
    Les régions sont des zones de la carte 2D (KMeans sur les coordonnées), pour que chaque étiquette désigne
    un endroit précis. Le thème est celui dont le score zero-shot moyen dépasse le plus la moyenne du catalogue."""
    cached = getattr(rec, "_map_regions", None)
    if cached is not None:
        return cached
    from sklearn.cluster import KMeans
    xy, b = rec.coords, rec.books
    cl = KMeans(n_clusters=10, n_init=4, random_state=0).fit_predict(xy)
    th = rec.pct["themes"]
    glob = th.mean(axis=0)
    out, used = [], set()
    sizes = {int(c): int((cl == c).sum()) for c in np.unique(cl)}
    for c in sorted(sizes, key=sizes.get, reverse=True):          # les plus grandes régions choisissent d'abord
        m = cl == c
        g = b.loc[m, "genre_main"].value_counts(normalize=True)
        genre = labels.fr(labels.GENRES, g.index[0]).split(" / ")[0]
        for j in np.argsort(-(th[m].mean(axis=0) - glob)):
            theme = labels.fr(labels.THEMES, rec.keys["themes"][int(j)]).split(",")[0].lower()
            if (genre, theme) not in used:
                break
        used.add((genre, theme))
        out.append(dict(cluster=int(c), x=float(np.median(xy[m, 0])), y=float(np.median(xy[m, 1])), n=int(m.sum()),
                        genre=genre, share=float(g.iloc[0]), theme=theme))
    rec._map_regions = out
    return out


def user_position(rec, result, k: int = 15):
    """Place l'utilisateur au centre (médiane) des k synopsis les plus proches de son texte, mesurés par cosinus
    dans l'espace d'origine de l'embedding. Plus fiable qu'une projection UMAP d'un texte nouveau, qui peut
    tomber loin de ses vrais voisins. None si le profil n'a pas de description."""
    raw = result.get("raw", {}).get("description")
    if raw is None:
        return None
    near = np.argsort(-raw)[:k]
    return np.median(rec.coords[near], axis=0)


def map_facts(rec, result, user_xy=None) -> dict:
    """Faits chiffrés pour lire la carte : région de l'étoile, voisinage, vraie proximité des 3 livres."""
    xy, b, top = rec.coords, rec.books, list(result["top"])
    facts = {"books": []}
    raw = result.get("raw", {}).get("description")
    for n, i in enumerate(top, 1):
        d = {"n": n, "title": b.at[i, "title"]}
        if raw is not None:                       # rang réel du synopsis (espace d'origine, pas la carte)
            d["rank"] = int((raw > raw[i]).sum()) + 1
        if user_xy is not None:
            d["map_dist"] = float(np.hypot(*(xy[i] - user_xy)))
        facts["books"].append(d)
    if user_xy is not None:
        dist = np.hypot(xy[:, 0] - user_xy[0], xy[:, 1] - user_xy[1])
        near = np.argsort(dist)[:200]
        g = b["genre_main"].iloc[near].value_counts(normalize=True)
        facts["neighbours"] = [(labels.fr(labels.GENRES, k).split(" / ")[0], float(v)) for k, v in g.head(3).items()]
        reg = map_regions(rec)
        r0 = min(reg, key=lambda r: np.hypot(r["x"] - user_xy[0], r["y"] - user_xy[1]))
        facts["region"] = f"{r0['genre']} · {r0['theme']}"
        facts["typical_dist"] = float(np.median(dist))      # distance médiane étoile -> livre quelconque
    facts["n"] = len(b)
    return facts


def similarity_map(rec, result, user_xy=None, color="score"):
    """Carte 2D (UMAP) des synopsis.

    color="score" : les livres les mieux notés pour ce profil en vert (plus foncé = meilleur score) ;
    color="genre" : couleur par genre. Les régions sont nommées, l'étoile est le profil, les numéros le top 3."""
    b, xy, top = rec.books, rec.coords, list(result["top"])
    fig = go.Figure()
    # 1. tout le catalogue, en fond discret
    fig.add_trace(go.Scattergl(x=xy[:, 0], y=xy[:, 1], mode="markers", name="Catalogue",
                               marker=dict(size=3.5, color="#d8cfbd", opacity=0.55),
                               text=b["title"], hovertemplate="%{text}<extra></extra>", showlegend=False))
    if color == "genre":
        main = b["genre_main"]
        for n, g in enumerate(main.value_counts().index[:7]):
            m = (main == g).to_numpy()
            name = labels.fr(labels.GENRES, g).split(" / ")[0]
            fig.add_trace(go.Scattergl(x=xy[m, 0], y=xy[m, 1], mode="markers", name=name,
                                       marker=dict(size=4, color=SERIES[n], opacity=0.5),
                                       text=b.loc[m, "title"], hovertemplate="%{text}<extra>" + name + "</extra>"))
    else:
        # 2. les 2 000 livres les mieux notés pour ce profil, colorés par score
        tot = result["total"]
        best = np.argsort(-tot)[:2000]
        best = best[tot[best] >= 0][::-1]                    # les meilleurs dessinés en dernier (au-dessus)
        fig.add_trace(go.Scattergl(x=xy[best, 0], y=xy[best, 1], mode="markers", name="2 000 meilleurs scores",
                                   marker=dict(size=5, color=tot[best], colorscale=[[0, "#e6dcc6"], [1, "#1e4d45"]],
                                               opacity=0.85, colorbar=dict(title=dict(text="score", side="right"),
                                                                           thickness=10, len=0.55, x=1.0)),
                                   text=b["title"].iloc[best], customdata=tot[best],
                                   hovertemplate="%{text}<br>score %{customdata:.2f}<extra></extra>", showlegend=False))
    # 3. noms des régions
    for r in map_regions(rec):
        fig.add_annotation(x=r["x"], y=r["y"], text=f"<b>{r['genre']}</b><br><i>{r['theme']}</i>", showarrow=False,
                           font=dict(size=11, color=INK2), bgcolor="rgba(246,241,231,0.75)", borderpad=2)
    # 4. traits étoile -> livres recommandés, puis les livres et l'étoile
    if user_xy is not None:
        for i in top:
            fig.add_trace(go.Scattergl(x=[user_xy[0], xy[i, 0]], y=[user_xy[1], xy[i, 1]], mode="lines",
                                     line=dict(color=INK, width=1.2, dash="dot"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattergl(x=xy[top, 0], y=xy[top, 1], mode="markers", name="Vos 3 livres",
                             marker=dict(size=22, color="#1e4d45", line=dict(color="white", width=2)),
                             hovertext=b["title"].iloc[top], hovertemplate="%{hovertext}<extra>recommandé</extra>"))
    for n, i in enumerate(top, 1):          # numéros en annotations (le texte WebGL s'affiche mal)
        fig.add_annotation(x=xy[i, 0], y=xy[i, 1], text=f"<b>{n}</b>", showarrow=False,
                           font=dict(color="white", size=12))
    if user_xy is not None:
        fig.add_trace(go.Scattergl(x=[user_xy[0]], y=[user_xy[1]], mode="markers", name="Vous",
                                 marker=dict(size=24, symbol="star", color=INK, line=dict(color="white", width=2)),
                                 hovertemplate="Votre profil, projeté sur la carte<extra></extra>"))
    # cadrage sur le cœur du nuage (les quelques points isolés écrasaient la carte)
    lo, hi = np.percentile(xy, 0.7, axis=0), np.percentile(xy, 99.3, axis=0)
    pad = (hi - lo) * 0.04
    fig.update_xaxes(showticklabels=False, title=None, showgrid=False, zeroline=False, range=[lo[0] - pad[0], hi[0] + pad[0]])
    fig.update_yaxes(showticklabels=False, title=None, showgrid=False, zeroline=False, range=[lo[1] - pad[1], hi[1] + pad[1]])
    fig = _layout(fig, None, 640)
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=30, l=0, r=0))
    return fig


def _blend(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def score_distribution(result, titles=None):
    """Haut : histogramme de tout le catalogue (dégradé beige → vert selon le score).
    Bas : zoom sur les 30 meilleurs scores, où les écarts entre recommandations deviennent lisibles."""
    from plotly.subplots import make_subplots

    total = result["total"]
    s = total[total >= 0]
    top = list(result["top"])
    counts, edges = np.histogram(s, bins=45)
    mids = (edges[:-1] + edges[1:]) / 2
    lo, hi = edges[0], edges[-1]
    colors = [_blend("#e9e1cf", "#1e4d45", ((m - lo) / max(1e-9, hi - lo)) ** 1.6) for m in mids]

    fig = make_subplots(rows=2, cols=1, row_heights=[0.56, 0.44], vertical_spacing=0.2,
                        subplot_titles=("Tout le catalogue", "Les 30 meilleurs scores"))
    fig.update_annotations(font=dict(size=13, color=INK2))     # titres des deux sous-graphiques
    fig.add_trace(go.Bar(x=mids, y=counts, width=(edges[1] - edges[0]) * 0.92, marker=dict(color=colors),
                         customdata=np.c_[edges[:-1], edges[1:]], showlegend=False,
                         hovertemplate="score %{customdata[0]:.2f} – %{customdata[1]:.2f}<br>%{y} livres<extra></extra>"),
                  row=1, col=1)
    if top:
        tmin = min(total[i] for i in top)
        share = (s >= tmin).mean() * 100
        fig.add_vrect(x0=tmin, x1=hi, fillcolor="#1e4d45", opacity=0.08, line_width=0, row=1, col=1)
        for n, i in enumerate(top):
            fig.add_vline(x=total[i], line=dict(color=INK, width=1.5, dash="dot"), row=1, col=1)
        fig.add_annotation(x=tmin, y=1, yref="y domain", xref="x", text=f"vos 3 livres : top {share:.2f} %".replace(".", ","),
                           showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#1e4d45", size=12))

    # zoom : rang 1 à 30 du classement (après filtres), recommandations en vert foncé
    rank = result["ranking"][:30]
    names = titles if titles is not None else [str(int(i)) for i in rank]
    in_top = [int(i) in top for i in rank]
    fig.add_trace(go.Bar(x=list(range(1, len(rank) + 1)), y=total[rank],
                         marker=dict(color=["#1e4d45" if t else "#c9d6d0" for t in in_top]),
                         text=[str(top.index(int(i)) + 1) if int(i) in top else "" for i in rank],
                         textposition="outside", textfont=dict(color="#1e4d45", size=12),
                         customdata=np.array(names, dtype=object)[: len(rank)] if titles is not None else None,
                         hovertemplate=("rang %{x} · %{customdata}<br>score %{y:.3f}<extra></extra>" if titles is not None
                                        else "rang %{x}<br>score %{y:.3f}<extra></extra>"),
                         showlegend=False), row=2, col=1)
    if len(rank):
        ymin, ymax = float(total[rank].min()), float(total[rank].max())
        span = max(ymax - ymin, 0.01)
        fig.update_yaxes(range=[ymin - span * 0.6, ymax + span * 0.25], row=2, col=1)
    fig.update_xaxes(title="score global", row=1, col=1)
    fig.update_yaxes(title="livres", row=1, col=1)
    fig.update_xaxes(title="rang dans le classement (vert foncé : vos recommandations)", dtick=5, row=2, col=1)
    fig.update_yaxes(title="score", tickformat=".2f", row=2, col=1)
    fig = _layout(fig, None, 560)
    fig.update_layout(bargap=0.05, margin=dict(t=40))
    return fig


def backend_bars(summary: pd.DataFrame, metric="nDCG@3"):
    fig = go.Figure()
    keys = summary[["mode", "lang"]].drop_duplicates().apply(tuple, axis=1).tolist()
    from .evaluation import MODE_FR
    for n, (mode, lang) in enumerate(keys):
        d = summary[(summary["mode"] == mode) & (summary["lang"] == lang)]
        lab = f"{MODE_FR.get(mode, mode)} · {lang.upper()}"
        fig.add_trace(go.Bar(x=d["backend"], y=d[metric], name=lab, marker=dict(color=SERIES[n], line=dict(color="white", width=2)),
                             hovertemplate=lab + " · %{x} : %{y:.3f}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1], title=metric)
    return _layout(fig, f"{metric} par modèle", 380)
