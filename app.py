"""GlassLab Web Application — Starlette backend wired to GlassFormAI models."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import uvicorn
from pymatgen.core import Element
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import (
    DATASET_01_PATH,
    DATASET_02_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from src.optimization import AlloyOptimizationProblem, compute_gamma
from src.prediction import GlassFormPredictor

WEB_DIR = PROJECT_ROOT / "web"

# Lazy-loaded singletons so server starts fast and models stay cached in memory
_predictor: GlassFormPredictor | None = None
_dataset_stats: Dict[str, Any] | None = None


def get_predictor() -> GlassFormPredictor:
    global _predictor
    if _predictor is None:
        _predictor = GlassFormPredictor()
    return _predictor


def get_dataset_stats() -> Dict[str, Any]:
    global _dataset_stats
    if _dataset_stats is not None:
        return _dataset_stats

    stats: Dict[str, Any] = {
        "clf_total": 0,
        "clf_positive": 0,
        "clf_negative": 0,
        "reg_total": 0,
        "dmax_count": 0,
        "tx_count": 0,
        "tg_count": 0,
        "tl_count": 0,
    }

    if DATASET_01_PATH.exists():
        df1 = pd.read_csv(DATASET_01_PATH, usecols=["Composition", "gfa"])
        df1 = df1.drop_duplicates(subset=["Composition"]).dropna(subset=["gfa"])
        stats["clf_total"] = int(len(df1))
        stats["clf_positive"] = int((df1["gfa"] == 1).sum())
        stats["clf_negative"] = int((df1["gfa"] == 0).sum())

    if DATASET_02_PATH.exists():
        df2 = pd.read_csv(
            DATASET_02_PATH, usecols=["composition", "tx", "tg", "tl", "dmax"]
        )
        df2 = df2.drop_duplicates(subset=["composition"]).dropna()
        stats["reg_total"] = int(len(df2))
        stats["dmax_count"] = int(df2["dmax"].notna().sum())
        stats["tx_count"] = int(df2["tx"].notna().sum())
        stats["tg_count"] = int(df2["tg"].notna().sum())
        stats["tl_count"] = int(df2["tl"].notna().sum())

    _dataset_stats = stats
    return stats


def _wt_to_at_formula(elements: List[Dict[str, Any]]) -> str:
    """Convert weight-percent element entries to an atomic-percent formula string."""
    moles: Dict[str, float] = {}
    for item in elements:
        sym = str(item.get("element", "")).strip()
        wt = float(item.get("amount", 0))
        if not sym or wt <= 0:
            continue
        atomic_mass = float(Element(sym).atomic_mass)
        moles[sym] = moles.get(sym, 0.0) + (wt / atomic_mass)

    total_moles = sum(moles.values())
    if total_moles <= 0:
        raise ValueError("Please provide at least one element with a positive amount.")

    return "".join(
        f"{sym}{(val / total_moles) * 100.0:.4f}" for sym, val in moles.items()
    )


async def index(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


async def api_overview(request: Request) -> JSONResponse:
    stats = await asyncio.to_thread(get_dataset_stats)
    summary_path = RESULTS_DIR / "baseline_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    return JSONResponse({"datasets": stats, "summary": summary})


async def api_predict(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    basis = str(payload.get("basis", "at")).lower()
    formula = str(payload.get("formula", "")).strip()
    elements = payload.get("elements")

    try:
        if not formula and isinstance(elements, list):
            if basis == "wt":
                formula = _wt_to_at_formula(elements)
            else:
                parts = []
                for item in elements:
                    sym = str(item.get("element", "")).strip()
                    amt = float(item.get("amount", 0))
                    if sym and amt > 0:
                        parts.append(f"{sym}{amt:g}")
                formula = "".join(parts)

        predictor = get_predictor()
        res = await asyncio.to_thread(predictor.predict, formula)

        tx = float(res["TX"])
        tg = float(res["TG"])
        tl = float(res["TL"])
        dmax = float(res["DMAX"])

        res["delta_Tx"] = tx - tg
        res["Trg"] = tg / tl if abs(tl) > 1e-9 else 0.0
        res["gamma"] = float(compute_gamma(tx, tg, tl))
        res["basis_used"] = basis
        res["DMAX"] = dmax
        return JSONResponse(res)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Prediction failed: {exc}"}, status_code=500)


async def api_evaluation(request: Request) -> JSONResponse:
    summary_path = RESULTS_DIR / "baseline_summary.json"
    if not summary_path.exists():
        return JSONResponse(
            {"error": "baseline_summary.json not found. Run main.py first."},
            status_code=404,
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plots = {
        "roc_curves": "/results/roc_curves.png"
        if (RESULTS_DIR / "roc_curves.png").exists()
        else None,
        "confusion_matrix": "/results/confusion_matrix.png"
        if (RESULTS_DIR / "confusion_matrix.png").exists()
        else None,
        "regression_pred_vs_actual": "/results/regression_pred_vs_actual.png"
        if (RESULTS_DIR / "regression_pred_vs_actual.png").exists()
        else None,
    }
    return JSONResponse({"summary": summary, "plots": plots})


async def api_explainability(request: Request) -> JSONResponse:
    imp_path = RESULTS_DIR / "classification_feature_importances.csv"
    if not imp_path.exists():
        return JSONResponse(
            {"error": "classification_feature_importances.csv not found."},
            status_code=404,
        )
    df = pd.read_csv(imp_path)
    return JSONResponse(
        {
            "total_ranked": int(len(df)),
            "selected_count": min(40, int(len(df))),
            "features": df.head(40).to_dict(orient="records"),
            "plot_url": "/results/top_features.png"
            if (RESULTS_DIR / "top_features.png").exists()
            else None,
        }
    )


async def api_optimization_cached(request: Request) -> JSONResponse:
    csv_path = RESULTS_DIR / "optimized_alloys.csv"
    if not csv_path.exists():
        return JSONResponse({"candidates": []})
    df = pd.read_csv(csv_path)
    df_unique = df.drop_duplicates(subset=["Composition"]).head(50)
    return JSONResponse({"candidates": df_unique.to_dict(orient="records")})


def _run_nsga2_sync(
    cu_bounds: List[float],
    ni_bounds: List[float],
    al_bounds: List[float],
    pop_size: int,
    n_gen: int,
    min_gfa: float,
) -> List[Dict[str, Any]]:
    problem = AlloyOptimizationProblem(
        xl=[cu_bounds[0], ni_bounds[0], al_bounds[0]],
        xu=[cu_bounds[1], ni_bounds[1], al_bounds[1]],
        min_gfa=min_gfa,
    )

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=0.02, eta=20),
        eliminate_duplicates=True,
    )

    result = minimize(
        problem,
        algorithm,
        termination=("n_gen", n_gen),
        seed=42,
        verbose=False,
    )

    if result.X is None:
        return []

    X_arr = np.atleast_2d(result.X)
    reg_f = problem.prepare_regression_features_batch(X_arr)
    clf_f = problem.prepare_classifier_features_batch(X_arr)
    tx_arr = problem.tx_model.predict(reg_f)
    tg_arr = problem.tg_model.predict(reg_f)
    tl_arr = problem.tl_model.predict(reg_f)
    prob_arr = problem.classifier.predict_proba(clf_f)[:, 1]

    rows = []
    seen = set()
    for i, x in enumerate(X_arr):
        comp = problem.get_composition(x)
        comp_str = " ".join(f"{el}{val:.2f}" for el, val in comp.items())
        if comp_str in seen:
            continue
        seen.add(comp_str)

        tx = float(tx_arr[i])
        tg = float(tg_arr[i])
        tl = float(tl_arr[i])
        prob = float(prob_arr[i])
        gamma = float(compute_gamma(tx, tg, tl))

        rows.append(
            {
                "Composition": comp_str,
                "Zr": round(float(comp["Zr"]), 2),
                "Cu": round(float(comp["Cu"]), 2),
                "Ni": round(float(comp["Ni"]), 2),
                "Al": round(float(comp["Al"]), 2),
                "Tx": tx,
                "Tg": tg,
                "Tl": tl,
                "Gamma": gamma,
                "GFA_probability": prob,
            }
        )

    rows.sort(key=lambda r: r["Gamma"], reverse=True)
    return rows


async def api_optimize(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    cu_bounds = payload.get("cu_bounds", [5.0, 20.0])
    ni_bounds = payload.get("ni_bounds", [5.0, 20.0])
    al_bounds = payload.get("al_bounds", [5.0, 10.0])
    pop_size = max(20, min(300, int(payload.get("pop_size", 60))))
    n_gen = max(10, min(300, int(payload.get("n_gen", 50))))
    min_gfa = max(0.0, min(0.99, float(payload.get("min_gfa", 0.5))))

    try:
        candidates = await asyncio.to_thread(
            _run_nsga2_sync, cu_bounds, ni_bounds, al_bounds, pop_size, n_gen, min_gfa
        )
        return JSONResponse({"candidates": candidates})
    except Exception as exc:
        return JSONResponse({"error": f"Optimization failed: {exc}"}, status_code=500)


routes = [
    Route("/", endpoint=index),
    Route("/api/overview", endpoint=api_overview),
    Route("/api/predict", endpoint=api_predict, methods=["POST"]),
    Route("/api/evaluation", endpoint=api_evaluation),
    Route("/api/explainability", endpoint=api_explainability),
    Route("/api/optimization", endpoint=api_optimization_cached),
    Route("/api/optimize", endpoint=api_optimize, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
    Mount("/results", app=StaticFiles(directory=str(RESULTS_DIR)), name="results"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    uvicorn.run(app, host="127.0.0.1", port=port)
