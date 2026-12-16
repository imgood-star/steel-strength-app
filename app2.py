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
        for key, title, best_fn, color in [('r2', 'R² 对比 (越高越好)', max, '#2ecc71'), ('rmse', 'RMSE 对比 (越低越好)', min, '#e74c3c')]:
            st.markdown(f"### {title}")
            vals = [R[n][key] for n in names]; target = best_fn(vals)
            fig, ax = plt.subplots(figsize=(10, 4))
            bars = ax.bar(names, vals, color=[color if v == target else '#3498db' for v in vals])
            ax.set_ylabel(key.upper()); ax.tick_params(axis='x', rotation=45); ax.grid(alpha=.3, axis='y')
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(vals)*.02, f'{v:.3f}', ha='center')
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

# Tab 4
with tab4:
    if 'results' not in st.session_state:
        st.warning("⚠️ 请先完成模型训练")
    else:
        R = st.session_state['results']; feats = st.session_state['feature_names']
        stats = st.session_state.get('feature_stats')
        p1, p2 = st.tabs(["🔮 正向预测", "🎯 逆向设计"])

        with p1:
            st.subheader("输入元素含量预测屈服强度")
            names = list(R); best = min(R, key=lambda k: R[k]['rmse'])
            sel = st.selectbox("选择模型", names, index=names.index(best), key="fwd_model")
            cols = st.columns(2); inputs = {}
            for i, f in enumerate(feats):
                default = float(stats.loc['50%', f]) if stats is not None and f in stats.columns else 0.0
                with cols[i % 2]:
                    inputs[f] = st.number_input(disp(f), value=default, min_value=0.0, max_value=100.0, step=0.01, format="%.4f", key=f"fwd_{f}")
            if st.button("🔮 预测屈服强度", type="primary"):
                try:
                    pred = R[sel]['model'].predict(pd.DataFrame([inputs], columns=feats))[0]
                    st.success(f"### 预测屈服强度: **{pred:.2f} MPa**")
                except Exception as e:
                    st.error(f"预测失败: {e}")

        with p2:
            st.subheader("输入目标屈服强度推测成分")
            fmap = {disp(f): f for f in feats}
            defaults = [d for d in fmap if d in ['C', 'Mn', 'Si', 'Cr', 'Ni', 'Mo', 'Al']]
            chosen = st.multiselect("勾选元素", list(fmap), default=defaults)
            allowed = [fmap[d] for d in chosen]
            if not allowed:
                st.warning("⚠️ 请至少选择一个元素")
            else:
                bounds = {}
                st.markdown("#### 🛠️ 元素边界 (wt%)")
                bcols = st.columns(3)
                for i, f in enumerate(allowed):
                    dmax = 35.0 if f in ['mn', 'cr', 'ni', 'al'] else 2.0
                    with bcols[i % 3]:
                        st.markdown(f"**{disp(f)}**")
                        a, b = st.columns(2)
                        lo = a.number_input("最小", 0.0, 0.0, 0.01, key=f"min_{f}")
                        hi = b.number_input("最大", 0.0, dmax, 0.01, key=f"max_{f}")
                        if lo >= hi:
                            st.error("最小值必须小于最大值"); bounds[f] = (0.0, 0.0)
                        else:
                            bounds[f] = (lo, hi)
                st.markdown("#### 🎯 目标与搜索")
                inv = st.selectbox("模型", list(R), key="inv_model")
                target = st.number_input("目标屈服强度 (MPa)", 0.0, 1500.0, 50.0)
                if st.button("🎯 寻找最佳成分组合", type="primary"):
                    if any(b[0] >= b[1] for b in bounds.values()):
                        st.error("❌ 边界设置错误"); st.stop()
                    with st.spinner("LHS 均匀搜索并去重..."):
                        try:
                            n = 50000; dims = len(allowed)
                            lo = np.array([bounds[f][0] for f in allowed]); hi = np.array([bounds[f][1] for f in allowed])
                            pts = qmc.scale(qmc.LatinHypercube(d=dims, seed=42).random(n), lo, hi)
                            rdf = pd.DataFrame(0.0, index=range(n), columns=feats)
                            for i, f in enumerate(allowed): rdf[f] = pts[:, i]
                            preds = R[inv]['model'].predict(rdf)
                            diff = np.abs(preds - target)
                            picked = []
                            for idx in diff.argsort():
                                if len(picked) >= 5: break
                                if all(np.linalg.norm(pts[idx] - pts[s]) >= .5 for s in picked): picked.append(idx)
                            top = rdf.iloc[picked].copy()
                            top.columns = [disp(c) for c in top.columns]
                            top.insert(0, "配方序号", [f"配方 {i+1}" for i in range(len(picked))])
                            top["预测屈服强度(MPa)"] = preds[picked].round(2)
                            top["误差(MPa)"] = diff[picked].round(2)
                            st.success(f"✅ 找到 {len(picked)} 种差异化候选配方")
                            show = top.loc[:, (top != 0).any(axis=0)]
                            st.dataframe(show.style.highlight_min(subset=["误差(MPa)"], color='#2ecc71'), use_container_width=True)
                            bcomp = rdf.iloc[picked[0]].values
                            st.markdown(f"#### 🏆 最佳推荐配方（预测值：{preds[picked[0]]:.2f} MPa）")
                            rdf_out = pd.DataFrame([bcomp], columns=feats).T
                            rdf_out.columns = ["推测成分含量 (wt%)"]
                            rdf_out = rdf_out[rdf_out.iloc[:, 0] > 0]
                            rdf_out.index = [disp(i) for i in rdf_out.index]
                            ca, cb = st.columns(2)
                            with ca:
                                st.dataframe(rdf_out, use_container_width=True)
                            with cb:
                                fig, ax = plt.subplots(figsize=(6, 4))
                                vals = rdf_out.iloc[:, 0]; mv = vals.max()
                                ax.bar(rdf_out.index, vals, color=['#e74c3c' if v == mv else 'skyblue' for v in vals])
                                ax.set_ylabel("含量 (wt%)"); ax.set_title("最佳配方成分分布")
                                plt.xticks(rotation=45); st.pyplot(fig); plt.close(fig)
                            st.info("💡 这些配方都能达到目标强度且成分差异较大，可结合实际冶炼成本或相图评估选择。")
                        except Exception as e:
                            st.error(f"逆向设计失败: {e}")

st.markdown("---")
st.caption("🔬 高阶屈服强度预测系统 | 物理边界约束 | LHS 智能寻优去重")
