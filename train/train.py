"""تدريب وتقييم مصنّف الإيماءات ومقارنته بالقواعد الهندسية.

    python train/train.py                       # يقرأ train/data/*.csv
    python train/train.py --data train/synthetic  # للتجربة على بيانات اصطناعية فقط

المخرجات في train/results/: report.md، metrics.json، مصفوفات الالتباس (PNG)، مقارنة الدقة،
وأهم الميزات. ويحفظ أفضل نموذج في server/models/pose_clf.joblib (إلا مع --no-save).

أسلوب التقييم (مهم لمصداقية الأرقام):
  • within-person: GroupKFold حسب "مقطع التسجيل" — لا يوجد تسرّب بين عينات متتالية متشابهة.
  • cross-person : Leave-One-Subject-Out — تدريب على أشخاص واختبار على شخص لم يُرَ أبداً (إن وُجد ≥ 2).
  • مقارنة عادلة: القواعد تُقيَّم على نفس عينات الاختبار تماماً.
"""
from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore")
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from features import extract, mirror  # noqa: E402
from gestures import classify  # noqa: E402

CLASSES = ["fist", "open", "point", "two", "pinch", "thumb", "horns", "shaka", "none"]


def load(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV files in {data_dir}. Record data with: python train/record.py --subject NAME")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    pts = df[[f"{c}{i}" for i in range(21) for c in "xy"]].to_numpy().reshape(-1, 21, 2)
    return df, pts


def models():
    return {
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
        "SVM-RBF": lambda: make_pipeline(StandardScaler(), SVC(C=5, probability=True, random_state=0)),
        "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=600, random_state=0)),
    }


def feats(pts, aug=False):
    X = [extract(p) for p in pts]
    if aug:  # انعكاس أفقي: يد يسرى/يمنى
        X += [extract(mirror(p)) for p in pts]
    return np.array(X)


def evaluate(df, pts, splitter, groups, y, rule_pred):
    """يرجع تنبؤات خارج العينة (out-of-fold) لكل نموذج + القواعد."""
    preds = {"Rules (geometric)": rule_pred}
    for name, mk in models().items():
        out = np.empty(len(y), dtype=object)
        for tr, te in splitter.split(pts, y, groups):
            clf = mk()
            ytr = np.concatenate([y[tr], y[tr]])  # عينات + انعكاسها
            clf.fit(feats(pts[tr], aug=True), ytr)
            out[te] = clf.predict(feats(pts[te]))
        preds[name] = out
    return preds


def summarize(y, preds):
    rows = {}
    for n, p in preds.items():
        rows[n] = {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro", labels=CLASSES, zero_division=0))}
    return rows


def plot_cm(y, p, title, path):
    cm = confusion_matrix(y, p, labels=CLASSES)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--no-save", action="store_true", help="لا تحفظ النموذج في server/models")
    ap.add_argument("--synthetic-note", action="store_true", help="اكتب في التقرير أن البيانات اصطناعية")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, pts = load(a.data)
    y = df["label"].to_numpy()
    subjects = df["subject"].to_numpy()
    segs = df["segment"].to_numpy()
    n_sub = len(set(subjects))
    t0 = time.time()
    rule_pred = np.array([classify([tuple(q) for q in p]) for p in pts], dtype=object)

    res = {"n_samples": int(len(y)), "n_subjects": int(n_sub), "class_counts": {k: int((y == k).sum()) for k in CLASSES}}
    report = ["# Pose classification report", ""]
    if a.synthetic_note:
        report += ["> **WARNING: this report was produced from SYNTHETIC data to test the pipeline. Do not present these numbers as real results.**", ""]
    report += [f"- samples: **{len(y)}**, subjects: **{n_sub}** ({', '.join(sorted(set(subjects)))})", "- classes: " + ", ".join(f"{k}={res['class_counts'][k]}" for k in CLASSES), ""]

    best_name, best_f1, best_preds = None, -1, None
    schemes = [("within-person (GroupKFold by recording segment)", GroupKFold(n_splits=min(5, len(set(segs)))), segs, "within")]
    if n_sub >= 2:
        schemes.append(("cross-person (Leave-One-Subject-Out)", LeaveOneGroupOut(), subjects, "cross"))
    for title, splitter, groups, key in schemes:
        preds = evaluate(df, pts, splitter, groups, y, rule_pred)
        summ = summarize(y, preds)
        res[key] = summ
        report += [f"## {title}", "", "| Method | Accuracy | Macro-F1 |", "|---|---|---|"]
        for n, s in summ.items():
            report.append(f"| {n} | {s['accuracy'] * 100:.1f}% | {s['macro_f1']:.3f} |")
        report.append("")
        # أفضل نموذج مدرَّب (حسب أصعب مخطط تقييم متاح)
        ml_only = {n: s for n, s in summ.items() if not n.startswith("Rules")}
        cand = max(ml_only, key=lambda n: ml_only[n]["macro_f1"])
        if key == schemes[-1][3]:
            best_name, best_f1, best_preds = cand, ml_only[cand]["macro_f1"], preds[cand]
        plot_cm(y, preds["Rules (geometric)"], f"Rules — {key}", os.path.join(a.out, f"cm_rules_{key}.png"))
        plot_cm(y, preds[cand], f"{cand} — {key}", os.path.join(a.out, f"cm_ml_{key}.png"))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        names = list(summ)
        ax.bar(names, [summ[n]["accuracy"] * 100 for n in names], color=["#999"] + ["#4a7"] * (len(names) - 1))
        ax.set_ylabel("Accuracy %")
        ax.set_ylim(0, 105)
        ax.set_title(f"Accuracy — {key}")
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"accuracy_{key}.png"), dpi=140)
        plt.close(fig)
        report += [f"![]({f'cm_rules_{key}.png'}) ![]({f'cm_ml_{key}.png'})", ""]

    report += [f"## Per-class report — {best_name}", "", "```", classification_report(y, best_preds, labels=CLASSES, zero_division=0), "```", ""]
    report += ["## Per-class report — Rules", "", "```", classification_report(y, rule_pred, labels=CLASSES, zero_division=0), "```", ""]

    # تدريب نهائي على كل البيانات + قياس زمن التنبؤ
    clf = models()[best_name]()
    clf.fit(feats(pts, aug=True), np.concatenate([y, y]))
    Xs = feats(pts[:200])
    t1 = time.perf_counter()
    for i in range(len(Xs)):
        clf.predict_proba(Xs[i : i + 1])
    ml_ms = (time.perf_counter() - t1) / len(Xs) * 1000
    t1 = time.perf_counter()
    for p in pts[:200]:
        classify([tuple(q) for q in p])
    rule_ms = (time.perf_counter() - t1) / 200 * 1000
    res["best_model"] = best_name
    res["predict_ms"] = {"ml": round(ml_ms, 3), "rules": round(rule_ms, 4)}
    report += ["## Cost per prediction", "", f"- {best_name}: {ml_ms:.3f} ms", f"- Rules: {rule_ms:.4f} ms", ""]

    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
        top = np.argsort(imp)[::-1][:10]
        report += ["## Top features (RandomForest)", ""] + [f"- feature #{int(i)}: {imp[i]:.3f}" for i in top] + [""]

    if not a.no_save:
        import joblib

        mp = os.path.join(HERE, "..", "server", "models")
        os.makedirs(mp, exist_ok=True)
        joblib.dump({"model": clf, "classes": list(clf.classes_) if hasattr(clf, "classes_") else CLASSES}, os.path.join(mp, "pose_clf.joblib"))
        report.append(f"Model saved to `server/models/pose_clf.joblib` ({best_name}). The game loads it automatically (set env `POSE_MODE=rules` to disable).")
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    open(os.path.join(a.out, "report.md"), "w", encoding="utf8").write("\n".join(report))
    print("\n".join(report[:30]))
    print(f"\nDone in {res['seconds']}s. See {a.out}")


if __name__ == "__main__":
    main()
