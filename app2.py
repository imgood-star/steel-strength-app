import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import qmc
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb

st.set_page_config(page_title="Steel Strength Predictor", page_icon="🔬", layout="wide")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
st.title("🔬 钢材屈服强度预测系统")

REQ_ELEMENTS = ['p', 's', 'cu', 'ni', 'mo', 'zr', 'b']
BAD_KW = ['tensile', 'strength', 'elongation', 'reduction', 'temp', 'time']


def disp(c):
    return c.capitalize() if len(c) <= 2 else c


def auto_detect_data(df):
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    target = next((c for c in num_cols if 'yield' in c.lower() and 'strength' in c.lower()), None)
    if not target or len(num_cols) < 2:
        return None
    feats = [c for c in num_cols if c != target and not any(k in c.lower() for k in BAD_KW)]
    for r in REQ_ELEMENTS:
        if r not in feats:
            df[r] = 0.0
            feats.append(r)
    feats = sorted(feats)
    out = df[feats + [target]].copy().rename(columns={target: 'yield_strength'})
    for c in feats:
        out[c] = pd.to_numeric(out[c], errors='coerce')
    out = out.dropna()
    if out.empty:
        return None
    st.success(f"✅ 解析成功: {out.shape[0]} 样本, {out.shape[1] - 1} 特征")
    return out


@st.cache_data
def load_data(content=None):
    if content is None:
        return None
    try:
        return auto_detect_data(pd.read_csv(io.StringIO(content)))
    except Exception as e:
        st.error(f"读取失败: {e}")
        return None


@st.cache_data
def demo_data():
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame({k: rng.uniform(*v, n) for k, v in {
        'c': (0.05, 1.2), 'mn': (0.2, 2), 'si': (0.1, 1), 'cr': (0, 18),
        'ni': (0, 12), 'mo': (0, 3), 'al': (0, 2), 'p': (0, .05),
        's': (0, .05), 'cu': (0, 1), 'zr': (0, .2), 'b': (0, .01)}.items()})
    df['yield_strength'] = (200 + 300*df.c + 60*df.mn + 80*df.si + 40*df.cr
                            + 30*df.ni + 100*df.mo + rng.normal(0, 40, n)).clip(150, 2500)
    return df


def scatter_grid(results):
    n = len(results)
    rows, cols = (n + 1) // 2, 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows))
    flat = axes.flatten() if n > 1 else [axes]
    for ax, (name, m) in zip(flat, results.items()):
        ax.scatter(m['y_test'], m['y_pred'], alpha=.5, s=20)
        lo = min(m['y_test'].min(), m['y_pred'].min())
        hi = max(m['y_test'].max(), m['y_pred'].max())
        ax.plot([lo, hi], [lo, hi], 'r--', label='理想')
        ax.set(xlabel='真实值 (MPa)', ylabel='预测值 (MPa)',
               title=f"{name}\nR²={m['r2']:.3f}, RMSE={m['rmse']:.1f}")
        ax.legend(); ax.grid(alpha=.3)
    for ax in flat[n:]:
        ax.set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close(fig)


tab1, tab2, tab3, tab4 = st.tabs(["📊 数据预览", "🤖 模型训练", "📈 性能对比", "🔮 预测与逆向设计"])

with st.sidebar:
    st.header("⚙️ 参数设置")
    test_size = st.slider("测试集比例", 0.1, 0.4, 0.2, 0.05)
    seed = int(st.number_input("随机种子", 0, 100, 42))
    st.markdown("---")
    st.header("🤖 选择模型")
    use_rf = st.checkbox("Random Forest", True)
    use_gb = st.checkbox("Gradient Boosting", True)
    use_xgb = st.checkbox("XGBoost", True)
    use_lgb = st.checkbox("LightGBM", True)
    train_btn = st.button("🚀 开始训练", type="primary", use_container_width=True)

# Tab 1
with tab1:
    st.header("📊 数据预览")
    up = st.file_uploader("上传 CSV 文件", type=['csv'])
    df = load_data(up.getvalue().decode('utf-8', errors='ignore')) if up else demo_data()
    if df is None:
        st.warning("⚠️ 请上传支持的数据文件")
    else:
        st.session_state['df'] = df
        c1, c2, c3 = st.columns(3)
        c1.metric("样本数", df.shape[0]); c2.metric("特征数", df.shape[1] - 1); c3.metric("目标", "屈服强度")
        show = df.head(10).rename(columns={c: ('Yield_Strength' if c == 'yield_strength' else disp(c)) for c in df.columns})
        st.dataframe(show, use_container_width=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(df['yield_strength'], bins=30, edgecolor='black', alpha=.7, color='steelblue')
        ax.set(xlabel='屈服强度 (MPa)', ylabel='频数'); st.pyplot(fig); plt.close(fig)

# Tab 2
with tab2:
    st.header("🤖 模型训练")
    if 'df' not in st.session_state:
        st.warning("⚠️ 请先在数据预览页加载数据")
    elif train_btn:
        df = st.session_state['df']
        X, y = df.drop('yield_strength', axis=1), df['yield_strength']
        st.session_state['feature_stats'] = X.describe()
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed)
        st.info(f"训练集: {Xtr.shape[0]} | 测试集: {Xte.shape[0]}")
        models = {}
        if use_rf: models["Random Forest"] = RandomForestRegressor(300, max_depth=12, random_state=seed, n_jobs=-1)
        if use_gb: models["Gradient Boosting"] = GradientBoostingRegressor(n_estimators=300, learning_rate=.05, max_depth=5, random_state=seed)
        if use_xgb: models["XGBoost"] = xgb.XGBRegressor(n_estimators=300, learning_rate=.05, max_depth=6, subsample=.9, colsample_bytree=.9, random_state=seed, n_jobs=-1)
        if use_lgb: models["LightGBM"] = lgb.LGBMRegressor(n_estimators=300, learning_rate=.05, max_depth=6, num_leaves=31, subsample=.9, colsample_bytree=.9, random_state=seed, n_jobs=-1, verbose=-1)
        if not models:
            st.error("请至少选择一个模型")
        else:
            results, bar = {}, st.progress(0)
            for i, (n, m) in enumerate(models.items()):
                m.fit(Xtr, ytr); p = m.predict(Xte)
                results[n] = {'model': m, 'mae': mean_absolute_error(yte, p),
                              'rmse': np.sqrt(mean_squared_error(yte, p)),
                              'r2': r2_score(yte, p), 'y_pred': p, 'y_test': yte}
                bar.progress((i + 1) / len(models)); st.success(f"✅ {n}")
            st.session_state.update(results=results, feature_names=X.columns.tolist())
            st.dataframe(pd.DataFrame([{'模型': n, 'MAE': f"{v['mae']:.2f}", 'RMSE': f"{v['rmse']:.2f}", 'R²': f"{v['r2']:.4f}"} for n, v in results.items()]), hide_index=True, use_container_width=True)
            best = min(results, key=lambda k: results[k]['rmse'])
            st.success(f"🏆 最佳: {best} (RMSE: {results[best]['rmse']:.2f})")
            scatter_grid(results)

# Tab 3
with tab3:
    st.header("📈 性能对比")
    if 'results' not in st.session_state:
        st.warning("⚠️ 请先完成模型训练")
    else:
        R = st.session_state['results']; names = list(R)
        for key, title, best_fn, color in [
            ('r2', 'R² 对比 (越高越好)', max, '#2ecc71'),
            ('rmse', 'RMSE 对比 (越低越好)', min, '#e74c3c')
        ]:
            st.markdown(f"### {title}")
            vals = [R[n][key] for n in names]
            fig, ax = plt.subplots(figsize=(8, 3))
            bars = ax.bar(names, vals, color=color, alpha=0.8)
            best_v = best_fn(vals)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v, f"{v:.3f}" if key == 'r2' else f"{v:.1f}",
                        ha='center', va='bottom', fontsize=9)
            ax.set_ylabel(key.upper())
            ax.grid(axis='y', alpha=.3)
            st.pyplot(fig); plt.close(fig)

# Tab 4
with tab4:
    st.header("🔮 预测与逆向设计")
    if 'results' not in st.session_state:
        st.warning("⚠️ 请先在模型训练页完成训练")
    else:
        R = st.session_state['results']
        best_name = min(R, key=lambda k: R[k]['rmse'])
        best_model = R[best_name]['model']
        st.caption(f"当前使用最佳模型: **{best_name}**")

        sub_tab1, sub_tab2 = st.tabs(["正向预测", "逆向设计（推测成分）"])

        # 正向预测
        with sub_tab1:
            st.subheader("输入成分预测屈服强度")
            feats = st.session_state['feature_names']
            vals = {}
            cols = st.columns(4)
            for i, f in enumerate(feats):
                with cols[i % 4]:
                    vals[f] = st.number_input(f"{disp(f)} (wt%)", min_value=0.0, max_value=100.0, value=0.1, step=0.01, key=f"fwd_{f}")
            if st.button("🔮 预测屈服强度"):
                X_in = pd.DataFrame([vals])[feats]
                pred = best_model.predict(X_in)[0]
                st.metric("预测屈服强度 (MPa)", f"{pred:.1f}")

        # 逆向设计
        with sub_tab2:
            st.subheader("输入目标屈服强度推测成分")
            default_elems = ['al', 'c', 'cr', 'mn', 'mo', 'ni', 'si']
            available = [f for f in st.session_state['feature_names']]
            selected = st.multiselect(
                "勾选元素",
                options=available,
                default=[e for e in default_elems if e in available],
                format_func=disp
            )
            if selected:
                st.markdown("#### 🔧 元素边界 (wt%)")
                bounds = {}
                for f in selected:
                    st.markdown(f"**{disp(f)}**")
                    c1, c2 = st.columns(2)
                    stat = st.session_state.get('feature_stats', pd.DataFrame()).get(f)
                    data_max = float(stat['max']) if stat is not None and not pd.isna(stat['max']) and stat['max'] > 0 else 10.0
                    max_limit = max(1.0, data_max * 1.2)
                    default_min = 0.0
                    default_max = min(1.0, max_limit)

                    with c1:
                        lo = st.number_input(
                            f"{disp(f)} 最小 (wt%)",
                            min_value=0.0,
                            max_value=max_limit,
                            value=default_min,
                            step=0.01,
                            key=f"min_{f}"
                        )
                    with c2:
                        hi = st.number_input(
                            f"{disp(f)} 最大 (wt%)",
                            min_value=lo,
                            max_value=max_limit,
                            value=max(lo, default_max),
                            step=0.01,
                            key=f"max_{f}"
                        )
                    bounds[f] = (lo, hi)

                st.markdown("---")
                target_ys = st.number_input("目标屈服强度 (MPa)", min_value=100.0, max_value=3000.0, value=600.0, step=10.0)
                n_samples = st.number_input("采样点数", min_value=100, max_value=10000, value=1000, step=100)

                if st.button("🧬 开始逆向设计", type="primary"):
                    sampler = qmc.LatinHypercube(d=len(selected), seed=seed)
                    sample_unit = sampler.random(n=n_samples)
                    l_bounds = [bounds[f][0] for f in selected]
                    u_bounds = [bounds[f][1] for f in selected]
                    samples = qmc.scale(sample_unit, l_bounds, u_bounds)

                    X_cand = pd.DataFrame(samples, columns=selected)
                    full_X = pd.DataFrame(0.0, index=range(n_samples), columns=st.session_state['feature_names'])
                    for f in selected:
                        full_X[f] = X_cand[f].values

                    preds = best_model.predict(full_X)
                    idx = np.argsort(np.abs(preds - target_ys))[:10]
                    out_df = full_X.iloc[idx].copy()
                    out_df.insert(0, "预测强度(MPa)", preds[idx])
                    out_df = out_df[['预测强度(MPa)'] + selected]
                    st.success("✅ 推荐成分方案（按接近目标强度排序）")
                    st.dataframe(out_df.rename(columns={c: disp(c) for c in selected}), use_container_width=True)
