import json
import os
import time
import warnings
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# file paths aur output folders
excel_path = "telcom_data (2).xlsx"
out_folder = "tellco_outputs"
chart_folder = os.path.join(out_folder, "plots")
script_ver = "1.2.0"
data_source = "telcom_data (2).xlsx"

apps_list = ["Social Media", "Google", "Email", "Youtube", "Netflix", "Gaming", "Other"]

# mysql connection settings (apne local credentials yahan ya env mein daal lena)
db_cfg = {
    "host": os.environ.get("MYSQL_HOST", "localhost"),
    "port": int(os.environ.get("MYSQL_PORT", "3306")),
    "user": os.environ.get("MYSQL_USER", "root"),
    "password": os.environ.get("MYSQL_PASSWORD", ""),
    "database": os.environ.get("MYSQL_DATABASE", "tellco_analytics"),
}


def make_folders():
    os.makedirs(out_folder, exist_ok=True)
    os.makedirs(chart_folder, exist_ok=True)


def clean_num_cols(df, cols):
    # missing values aur outliers ko column ke mean se replace kar rahe hain
    df_clean = df.copy()
    for c in cols:
        if c not in df_clean.columns:
            continue
        s = pd.to_numeric(df_clean[c], errors="coerce")
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1

        if pd.notna(iqr) and iqr > 0:
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            outlier_mask = (s < low) | (s > high)
            avg_val = s[~outlier_mask].dropna().mean()
            if pd.isna(avg_val):
                avg_val = s.dropna().mean()
            if pd.isna(avg_val):
                avg_val = 0.0
            s = s.fillna(avg_val)
            s = np.where(outlier_mask, avg_val, s)
        else:
            avg_val = s.dropna().mean()
            if pd.isna(avg_val):
                avg_val = 0.0
            s = s.fillna(avg_val)

        df_clean[c] = s
    return df_clean


def add_app_and_total_cols(df):
    temp = df.copy()
    for app in apps_list:
        dl = pd.to_numeric(temp.get(f"{app} DL (Bytes)", 0), errors="coerce").fillna(0.0)
        ul = pd.to_numeric(temp.get(f"{app} UL (Bytes)", 0), errors="coerce").fillna(0.0)
        temp[f"{app} Total (Bytes)"] = dl + ul

    temp["Total DL (Bytes)"] = pd.to_numeric(temp.get("Total DL (Bytes)", 0), errors="coerce").fillna(0.0)
    temp["Total UL (Bytes)"] = pd.to_numeric(temp.get("Total UL (Bytes)", 0), errors="coerce").fillna(0.0)
    temp["Total DL+UL (Bytes)"] = temp["Total DL (Bytes)"] + temp["Total UL (Bytes)"]
    temp["Dur. (ms)"] = pd.to_numeric(temp.get("Dur. (ms)", 0), errors="coerce").fillna(0.0)
    return temp


# --- MySQL link aur verification ---
def get_mysql_conn(with_db=True):
    cfg = db_cfg.copy()
    dbname = cfg.pop("database")
    try:
        import mysql.connector

        return "mysql.connector", mysql.connector.connect(
            host=cfg["host"],
            port=cfg["port"],
            user=cfg["user"],
            password=cfg["password"],
            database=dbname if with_db else None,
        )
    except ImportError:
        pass

    try:
        import pymysql

        return "pymysql", pymysql.connect(
            host=cfg["host"],
            port=cfg["port"],
            user=cfg["user"],
            password=cfg["password"],
            database=dbname if with_db else None,
            autocommit=False,
        )
    except ImportError as err:
        raise RuntimeError("pymysql ya mysql-connector-python install karo pehle") from err


def push_table_mysql(cur, df, tbl_name):
    d = df.copy()
    d.columns = [
        "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(col)).strip("_") or f"c_{idx}"
        for idx, col in enumerate(d.columns)
    ]
    d = d.where(pd.notna(d), None)

    col_sql = []
    for col, dt in d.dtypes.items():
        if pd.api.types.is_integer_dtype(dt):
            t = "BIGINT"
        elif pd.api.types.is_float_dtype(dt):
            t = "DOUBLE"
        else:
            t = "VARCHAR(255)"
        col_sql.append(f"`{col}` {t}")

    cur.execute(f"DROP TABLE IF EXISTS `{tbl_name}`")
    cur.execute(f"CREATE TABLE `{tbl_name}` ({', '.join(col_sql)})")

    if len(d) > 0:
        cols_str = ", ".join(f"`{c}`" for c in d.columns)
        ph = ", ".join(["%s"] * len(d.columns))
        sql = f"INSERT INTO `{tbl_name}` ({cols_str}) VALUES ({ph})"
        recs = [tuple(r) for r in d.itertuples(index=False, name=None)]
        step = 2000
        for start in range(0, len(recs), step):
            cur.executemany(sql, recs[start : start + step])


def link_mysql_and_check(t1_out, t2_out, t3_out, t4_out):
    print("\n--- MySQL Link Check ---")
    dbname = db_cfg["database"]
    try:
        drv, conn = get_mysql_conn(with_db=False)
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{dbname}`")
        conn.commit()
        cur.close()
        conn.close()

        drv, conn = get_mysql_conn(with_db=True)
        cur = conn.cursor()

        tbl_map = {
            "user_overview_metrics": t1_out["overview_df"].head(5000),
            "user_engagement_clusters": t2_out["eng_df"],
            "user_experience_clusters": t3_out["exp_df"],
            "user_satisfaction_scores": t4_out["sat_df"],
        }
        for name, frame in tbl_map.items():
            push_table_mysql(cur, frame, name)
        conn.commit()

        cur.execute("SHOW TABLES")
        tables = [row[0] for row in cur.fetchall()]
        print(f"MySQL linked via {drv} -> database `{dbname}`")
        for t in tables:
            cur.execute(f"SELECT COUNT(*) FROM `{t}`")
            print(f"  {t}: {cur.fetchone()[0]} rows")

        cur.close()
        conn.close()
    except Exception as exc:
        print(f"MySQL abhi connect nahi ho paya: {exc}")
        print("MySQL service start karo, db_cfg check karo, aur `pip install pymysql` run karo.")


# --- Task 1: User Overview ---
def task1_overview(df):
    print("\n=== Task 1: User Overview ===")
    out = {}

    h_series = df["Handset Type"].dropna()
    h_series = h_series[h_series.astype(str).str.lower() != "undefined"]
    top10_handsets = h_series.value_counts().head(10)

    m_series = df["Handset Manufacturer"].dropna()
    m_series = m_series[m_series.astype(str).str.lower() != "undefined"]
    top3_mfg = m_series.value_counts().head(3)

    top5_mfg_handsets = {}
    for mfg in top3_mfg.index:
        sub = df[df["Handset Manufacturer"] == mfg]["Handset Type"].dropna()
        sub = sub[sub.astype(str).str.lower() != "undefined"]
        top5_mfg_handsets[mfg] = sub.value_counts().head(5)

    out["top10_handsets"] = top10_handsets
    out["top3_mfg"] = top3_mfg
    out["top5_mfg_handsets"] = top5_mfg_handsets

    prep = add_app_and_total_cols(df)
    u_df = prep.dropna(subset=["MSISDN/Number"]).copy()
    u_df["MSISDN/Number"] = u_df["MSISDN/Number"].astype(str)

    agg_map = {
        "Bearer Id": "count",
        "Dur. (ms)": "sum",
        "Total DL (Bytes)": "sum",
        "Total UL (Bytes)": "sum",
        "Total DL+UL (Bytes)": "sum",
    }
    for app in apps_list:
        agg_map[f"{app} Total (Bytes)"] = "sum"

    user_grp = u_df.groupby("MSISDN/Number", as_index=False).agg(agg_map)
    user_grp = user_grp.rename(columns={"Bearer Id": "xDR Sessions"})

    num_cols = [
        "xDR Sessions",
        "Dur. (ms)",
        "Total DL (Bytes)",
        "Total UL (Bytes)",
        "Total DL+UL (Bytes)",
    ] + [f"{app} Total (Bytes)" for app in apps_list]

    user_clean = clean_num_cols(user_grp, num_cols)

    disp_rows = []
    for col in num_cols:
        col_s = user_clean[col]
        disp_rows.append({
            "Variable": col,
            "Mean": col_s.mean(),
            "Median": col_s.median(),
            "Std": col_s.std(),
            "Var": col_s.var(),
            "Min": col_s.min(),
            "Max": col_s.max(),
            "Range": col_s.max() - col_s.min(),
            "IQR": col_s.quantile(0.75) - col_s.quantile(0.25),
            "Skew": col_s.skew(),
        })
    out["overview_df"] = user_clean
    out["stats_table"] = pd.DataFrame(disp_rows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    hist_cols = ["xDR Sessions", "Dur. (ms)", "Total DL+UL (Bytes)", "Gaming Total (Bytes)"]
    for ax, c in zip(axes.flat, hist_cols):
        ax.hist(user_clean[c], bins=30, color="#2563eb", alpha=0.85, edgecolor="white")
        ax.set_title(f"{c} Distribution")
        ax.set_xlabel(c)
        ax.set_ylabel("Users")
    plt.tight_layout()
    plt.savefig(os.path.join(chart_folder, "task1_univariate_histograms.png"), dpi=150)
    plt.close(fig)

    bivar_r = {}
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    sample_u = user_clean.sample(min(2000, len(user_clean)), random_state=42)
    for ax, app in zip(axes.flat[:-1], apps_list):
        c = f"{app} Total (Bytes)"
        r_val = user_clean[c].corr(user_clean["Total DL+UL (Bytes)"])
        bivar_r[app] = r_val
        ax.scatter(sample_u[c] / 1e9, sample_u["Total DL+UL (Bytes)"] / 1e9, alpha=0.35, s=10)
        ax.set_title(f"{app} vs Total (r={r_val:.2f})")
        ax.set_xlabel(f"{app} (GB)")
        ax.set_ylabel("Total DL+UL (GB)")
    axes.flat[-1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(chart_folder, "task1_bivariate_apps.png"), dpi=150)
    plt.close(fig)
    out["bivar_corr"] = bivar_r

    user_clean["Dur_Decile"] = pd.qcut(
        user_clean["Dur. (ms)"].rank(method="first"), q=10, labels=[f"D{i}" for i in range(1, 11)]
    )
    out["decile_data"] = user_clean.groupby("Dur_Decile", observed=False)["Total DL+UL (Bytes)"].agg(
        ["count", "sum", "mean"]
    )

    app_c = [f"{app} Total (Bytes)" for app in apps_list]
    corr_mat = user_clean[app_c].corr()
    out["app_corr_matrix"] = corr_mat

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr_mat.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(apps_list)))
    ax.set_yticks(range(len(apps_list)))
    ax.set_xticklabels(apps_list, rotation=45, ha="right")
    ax.set_yticklabels(apps_list)
    for r_i in range(len(apps_list)):
        for c_i in range(len(apps_list)):
            ax.text(c_i, r_i, f"{corr_mat.values[r_i, c_i]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Correlation")
    plt.title("App Traffic Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(chart_folder, "task1_app_correlation.png"), dpi=150)
    plt.close(fig)

    sc = StandardScaler()
    scaled_t1 = sc.fit_transform(user_clean[num_cols])
    pca = PCA(n_components=min(5, len(num_cols)), random_state=42)
    pca.fit(scaled_t1)
    out["pca_var_ratio"] = pca.explained_variance_ratio_
    out["pca_cum_var"] = np.cumsum(pca.explained_variance_ratio_)
    return out


# --- Task 2: User Engagement ---
def task2_engagement(df):
    print("\n=== Task 2: User Engagement ===")
    prep = add_app_and_total_cols(df)
    valid = prep.dropna(subset=["MSISDN/Number"]).copy()
    valid["MSISDN/Number"] = valid["MSISDN/Number"].astype(str)

    eng = valid.groupby("MSISDN/Number", as_index=False).agg({
        "Bearer Id": "count",
        "Dur. (ms)": "sum",
        "Total DL+UL (Bytes)": "sum",
    }).rename(columns={
        "Bearer Id": "Sessions_Frequency",
        "Dur. (ms)": "Session_Duration_ms",
        "Total DL+UL (Bytes)": "Total_Traffic_Bytes",
    })

    eng_clean = clean_num_cols(eng, ["Sessions_Frequency", "Session_Duration_ms", "Total_Traffic_Bytes"])

    top10_metrics = {
        m: eng_clean.nlargest(10, m)[["MSISDN/Number", m]]
        for m in ["Sessions_Frequency", "Session_Duration_ms", "Total_Traffic_Bytes"]
    }

    scaler = StandardScaler()
    X_eng = scaler.fit_transform(eng_clean[["Sessions_Frequency", "Session_Duration_ms", "Total_Traffic_Bytes"]])

    km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    eng_clean["Engagement_Cluster"] = km3.fit_predict(X_eng)

    cluster_tbl = eng_clean.groupby("Engagement_Cluster")[
        ["Sessions_Frequency", "Session_Duration_ms", "Total_Traffic_Bytes"]
    ].agg(["min", "max", "mean", "sum"])

    top10_apps = {}
    app_totals = {}
    for app in apps_list:
        col = f"{app} Total (Bytes)"
        au = valid.groupby("MSISDN/Number", as_index=False)[col].sum()
        au = clean_num_cols(au, [col])
        top10_apps[app] = au.nlargest(10, col)[["MSISDN/Number", col]]
        app_totals[app] = au[col].sum()

    app_series = pd.Series(app_totals).sort_values(ascending=False)
    top3_apps = app_series.head(3)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(top3_apps.index, top3_apps.values / 1e12, color=["#1d4ed8", "#ea580c", "#16a34a"])
    ax.set_title("Top 3 Apps by Traffic (TB)")
    ax.set_ylabel("Traffic (TB)")
    plt.tight_layout()
    plt.savefig(os.path.join(chart_folder, "task2_top3_apps.png"), dpi=150)
    plt.close(fig)

    sse = []
    ks = list(range(1, 9))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_eng)
        sse.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, sse, marker="o", color="#0d9488")
    ax.set_title("Elbow Curve (Engagement)")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    ax.set_xticks(ks)
    plt.tight_layout()
    plt.savefig(os.path.join(chart_folder, "task2_elbow_curve.png"), dpi=150)
    plt.close(fig)

    return {
        "eng_df": eng_clean,
        "scaler": scaler,
        "X_eng": X_eng,
        "km3": km3,
        "top10_metrics": top10_metrics,
        "cluster_tbl": cluster_tbl,
        "top10_apps": top10_apps,
        "app_series": app_series,
        "elbow_sse": dict(zip(ks, sse)),
    }


# --- Task 3: Experience Analytics ---
def task3_experience(df):
    print("\n=== Task 3: Experience Analytics ===")
    d = df.copy()
    d["TCP_Retrans_Bytes"] = (
        pd.to_numeric(d.get("TCP DL Retrans. Vol (Bytes)", 0), errors="coerce").fillna(0.0)
        + pd.to_numeric(d.get("TCP UL Retrans. Vol (Bytes)", 0), errors="coerce").fillna(0.0)
    )
    d["Avg_RTT_ms"] = (
        pd.to_numeric(d.get("Avg RTT DL (ms)", 0), errors="coerce").fillna(0.0)
        + pd.to_numeric(d.get("Avg RTT UL (ms)", 0), errors="coerce").fillna(0.0)
    ) / 2.0
    d["Avg_Throughput_kbps"] = (
        pd.to_numeric(d.get("Avg Bearer TP DL (kbps)", 0), errors="coerce").fillna(0.0)
        + pd.to_numeric(d.get("Avg Bearer TP UL (kbps)", 0), errors="coerce").fillna(0.0)
    )

    valid = d.dropna(subset=["MSISDN/Number"]).copy()
    valid["MSISDN/Number"] = valid["MSISDN/Number"].astype(str)

    def get_mode_handset(s):
        clean_s = s.dropna()
        clean_s = clean_s[clean_s.astype(str).str.lower() != "undefined"]
        if len(clean_s) == 0:
            return "Unknown"
        return clean_s.mode().iloc[0]

    exp = valid.groupby("MSISDN/Number", as_index=False).agg({
        "TCP_Retrans_Bytes": "mean",
        "Avg_RTT_ms": "mean",
        "Avg_Throughput_kbps": "mean",
        "Handset Type": get_mode_handset,
    })

    exp_clean = clean_num_cols(exp, ["TCP_Retrans_Bytes", "Avg_RTT_ms", "Avg_Throughput_kbps"])
    exp_clean["Handset Type"] = exp_clean["Handset Type"].fillna("Unknown")

    ext_stats = {}
    for col in ["TCP_Retrans_Bytes", "Avg_RTT_ms", "Avg_Throughput_kbps"]:
        ext_stats[col] = {
            "top_10": exp_clean.nlargest(10, col)[["MSISDN/Number", col]],
            "bottom_10": exp_clean.nsmallest(10, col)[["MSISDN/Number", col]],
            "freq_10": exp_clean[col].value_counts().head(10),
        }

    h_tbl = exp_clean.groupby("Handset Type", as_index=False).agg({
        "Avg_Throughput_kbps": ["count", "mean", "median", "std"],
        "TCP_Retrans_Bytes": ["mean", "median", "std"],
    })
    h_tbl.columns = [
        "Handset Type",
        "Users",
        "TP_Mean_kbps",
        "TP_Median_kbps",
        "TP_Std_kbps",
        "TCP_Mean_Bytes",
        "TCP_Median_Bytes",
        "TCP_Std_Bytes",
    ]
    top_h_exp = h_tbl.sort_values("Users", ascending=False).head(10)

    sc_exp = StandardScaler()
    X_exp = sc_exp.fit_transform(exp_clean[["TCP_Retrans_Bytes", "Avg_RTT_ms", "Avg_Throughput_kbps"]])
    km_exp = KMeans(n_clusters=3, random_state=42, n_init=10)
    exp_clean["Experience_Cluster"] = km_exp.fit_predict(X_exp)

    exp_cluster_tbl = exp_clean.groupby("Experience_Cluster")[
        ["TCP_Retrans_Bytes", "Avg_RTT_ms", "Avg_Throughput_kbps"]
    ].agg(["count", "mean", "median"])

    return {
        "exp_df": exp_clean,
        "scaler": sc_exp,
        "X_exp": X_exp,
        "km_exp": km_exp,
        "ext_stats": ext_stats,
        "top_h_exp": top_h_exp,
        "exp_cluster_tbl": exp_cluster_tbl,
    }


# --- Task 4: Satisfaction & Model Tracking ---
def task4_satisfaction(t2_out, t3_out):
    print("\n=== Task 4: Satisfaction & Tracking ===")
    t_start = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()

    eng_df = t2_out["eng_df"]
    exp_df = t3_out["exp_df"]
    X_eng = t2_out["X_eng"]
    X_exp = t3_out["X_exp"]
    km_eng = t2_out["km3"]
    km_exp = t3_out["km_exp"]

    eng_avg = eng_df.groupby("Engagement_Cluster")[["Sessions_Frequency", "Total_Traffic_Bytes"]].mean()
    low_eng_idx = int((eng_avg["Sessions_Frequency"].rank() + eng_avg["Total_Traffic_Bytes"].rank()).idxmin())

    exp_avg = exp_df.groupby("Experience_Cluster")[
        ["TCP_Retrans_Bytes", "Avg_RTT_ms", "Avg_Throughput_kbps"]
    ].mean()
    bad_exp_rank = (
        exp_avg["TCP_Retrans_Bytes"].rank()
        + exp_avg["Avg_RTT_ms"].rank()
        - exp_avg["Avg_Throughput_kbps"].rank()
    )
    worst_exp_idx = int(bad_exp_rank.idxmax())

    eng_score = cdist(X_eng, km_eng.cluster_centers_[low_eng_idx].reshape(1, -1), metric="euclidean").flatten()
    exp_score = cdist(X_exp, km_exp.cluster_centers_[worst_exp_idx].reshape(1, -1), metric="euclidean").flatten()

    sat = pd.merge(
        pd.DataFrame({"MSISDN/Number": eng_df["MSISDN/Number"], "Engagement_Score": eng_score}),
        pd.DataFrame({"MSISDN/Number": exp_df["MSISDN/Number"], "Experience_Score": exp_score}),
        on="MSISDN/Number",
        how="inner",
    )
    sat["Satisfaction_Score"] = 0.5 * (sat["Engagement_Score"] + sat["Experience_Score"])
    top10_sat = sat.nlargest(10, "Satisfaction_Score")

    X_m = sat[["Engagement_Score", "Experience_Score"]].values
    y_m = sat["Satisfaction_Score"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X_m, y_m, test_size=0.2, random_state=42)

    alpha_p = 1.0
    reg = Ridge(alpha=alpha_p, random_state=42)
    reg.fit(X_tr, y_tr)
    preds = reg.predict(X_te)

    reg_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_te, preds))),
        "mae": float(mean_absolute_error(y_te, preds)),
        "r2": float(r2_score(y_te, preds)),
        "coef": reg.coef_.tolist(),
        "intercept": float(reg.intercept_),
    }

    km2 = KMeans(n_clusters=2, random_state=42, n_init=10)
    sat["Satisfaction_Cluster_k2"] = km2.fit_predict(sat[["Engagement_Score", "Experience_Score"]])

    sat_cluster_tbl = sat.groupby("Satisfaction_Cluster_k2")[
        ["Satisfaction_Score", "Experience_Score", "Engagement_Score"]
    ].agg(["count", "mean"])

    csv_out = os.path.join(out_folder, "user_satisfaction_scores.csv")
    sat.to_csv(csv_out, index=False)

    t_end = datetime.now(timezone.utc).isoformat()
    elapsed = round(time.perf_counter() - wall_start, 4)

    log_data = {
        "version": script_ver,
        "start_time": t_start,
        "end_time": t_end,
        "duration_sec": elapsed,
        "source": data_source,
        "model": "Ridge",
        "params": {"alpha": alpha_p, "test_size": 0.2, "random_state": 42, "k": 2},
        "metrics": reg_metrics,
        "artifacts": [csv_out],
    }
    log_path = os.path.join(out_folder, "model_tracking_report.json")
    with open(log_path, "w", encoding="utf-8") as fp:
        json.dump(log_data, fp, indent=2)

    return {
        "sat_df": sat,
        "top10_sat": top10_sat,
        "reg_metrics": reg_metrics,
        "sat_cluster_tbl": sat_cluster_tbl,
        "csv_out": csv_out,
        "log_path": log_path,
    }


def main():
    make_folders()
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"File nahi mili: {excel_path}")

    raw_df = pd.read_excel(excel_path)
    t1 = task1_overview(raw_df)
    t2 = task2_engagement(raw_df)
    t3 = task3_experience(raw_df)
    t4 = task4_satisfaction(t2, t3)

    print("\nDone! Top satisfied users:")
    print(t4["top10_sat"])
    print("Model metrics:", t4["reg_metrics"])
    print("CSV saved at:", t4["csv_out"])
    print("Log saved at:", t4["log_path"])
    link_mysql_and_check(t1, t2, t3, t4)


if __name__ == "__main__":
    main()
