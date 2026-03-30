import json
import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import plotly.express as px
from sklearn.datasets import make_blobs, make_classification, make_regression, make_moons, make_circles
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score

MODELS = {
    "kmeans": {
        "name": "K-Means",
        "type": "unsupervised",
        "category": "聚类",
        "summary": "经典划分式聚类，通过迭代更新簇中心完成样本划分。",
        "principle": "K-Means 通过最小化簇内平方和实现聚类，核心是‘分配样本到最近中心’与‘更新中心’的交替迭代。适合球状簇、低噪声场景，教学中非常适合用于解释无监督学习、距离度量与聚类中心更新机制。",
        "visual": "scatter",
        "params": [{"key": "n_clusters", "label": "K 值", "min": 2, "max": 8, "step": 1, "value": 3}],
        "badge": "KM"
    },
    "hierarchical": {
        "name": "Hierarchical Clustering",
        "type": "unsupervised",
        "category": "聚类",
        "summary": "通过逐步合并或拆分形成层次结构，适合展示聚类树思想。",
        "principle": "层次聚类不需要先给出明确的训练过程假设，而是通过样本间距离递归构造层次结构。凝聚型从每个样本各自为簇开始，不断合并最近簇；分裂型则反之。课堂展示常配合树状图解释层级结构与距离准则。",
        "visual": "scatter",
        "params": [{"key": "n_clusters", "label": "簇数", "min": 2, "max": 8, "step": 1, "value": 4}],
        "badge": "HC"
    },
    "dbscan": {
        "name": "DBSCAN",
        "type": "unsupervised",
        "category": "聚类",
        "summary": "基于密度的聚类，可识别任意形状簇并区分噪声点。",
        "principle": "DBSCAN 通过 eps 邻域与 min_samples 定义核心点、边界点和噪声点，能识别非球状簇。它非常适合课堂上演示‘密度可达’概念以及聚类与异常检测的关系。",
        "visual": "scatter",
        "params": [
            {"key": "eps", "label": "eps", "min": 0.1, "max": 1.0, "step": 0.05, "value": 0.3},
            {"key": "min_samples", "label": "min_samples", "min": 3, "max": 12, "step": 1, "value": 5}
        ],
        "badge": "DB"
    },
    "pca": {
        "name": "PCA",
        "type": "unsupervised",
        "category": "降维",
        "summary": "线性降维核心模型，用主成分捕捉最大方差方向。",
        "principle": "PCA 通过协方差矩阵分解或奇异值分解寻找数据方差最大的正交方向，并将高维数据投影到低维空间。它适合解释‘降维为什么能保留主要信息’与‘主成分贡献率’。",
        "visual": "scatter",
        "params": [{"key": "n_components", "label": "主成分数", "min": 2, "max": 3, "step": 1, "value": 2}],
        "badge": "PC"
    },
    "fa": {
        "name": "Factor Analysis",
        "type": "unsupervised",
        "category": "降维",
        "summary": "通过潜在因子解释变量相关性，常用于潜在结构挖掘。",
        "principle": "因子分析假设观测变量由少量潜在因子与误差项共同生成。与 PCA 强调方差最大化不同，FA 更强调潜变量解释，是教学中对比‘统计降维’与‘潜变量建模’的好例子。",
        "visual": "scatter",
        "params": [{"key": "n_components", "label": "因子数", "min": 2, "max": 3, "step": 1, "value": 2}],
        "badge": "FA"
    },
    "ae": {
        "name": "AutoEncoder",
        "type": "unsupervised",
        "category": "深度特征学习",
        "summary": "通过编码器-解码器结构学习紧凑表示，适合展示表示学习思想。",
        "principle": "自编码器通过最小化输入与重构输出的误差学习低维表示。比赛版本中使用‘瓶颈层编码可视化 + 重构误差示意’方式呈现教学逻辑，便于解释表示学习、特征压缩和非线性降维。",
        "visual": "line",
        "params": [{"key": "latent_dim", "label": "潜在维度", "min": 2, "max": 8, "step": 1, "value": 3}],
        "badge": "AE"
    },
    "gan": {
        "name": "CycleGAN / GAN",
        "type": "unsupervised",
        "category": "生成式学习",
        "summary": "通过生成器与判别器博弈学习数据分布，适合展示生成思想。",
        "principle": "GAN 通过生成器和判别器的对抗训练逼近真实数据分布；CycleGAN 进一步引入循环一致性，在无配对样本下实现域转换。原型站点中采用‘训练损失曲线 + 生成分布示意 + Python 代码’来辅助教学说明。",
        "visual": "line",
        "params": [{"key": "epochs", "label": "训练轮数", "min": 20, "max": 200, "step": 10, "value": 80}],
        "badge": "GN"
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "线性分类基准模型，常用于讲解分类边界与概率输出。",
        "principle": "逻辑回归将线性组合通过 Sigmoid 映射为概率，再用交叉熵优化分类效果。它是最适合教学中展示‘从线性回归到分类概率’的入门模型。",
        "visual": "decision",
        "params": [{"key": "c", "label": "正则强度倒数 C", "min": 0.1, "max": 3.0, "step": 0.1, "value": 1.0}],
        "badge": "LR"
    },
    "svm": {
        "name": "SVM",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "通过最大间隔思想构建分类器，适合展示核方法。",
        "principle": "支持向量机通过寻找最大化分类间隔的超平面提升泛化能力。核函数能将非线性问题映射到高维空间，是教学中解释‘线性不可分如何处理’的经典模型。",
        "visual": "decision",
        "params": [{"key": "c", "label": "C", "min": 0.1, "max": 3.0, "step": 0.1, "value": 1.0}],
        "badge": "SV"
    },
    "decision_tree": {
        "name": "Decision Tree",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "基于规则划分特征空间，具有很强可解释性。",
        "principle": "决策树通过信息增益、基尼指数等准则递归切分特征空间，形成规则树。它非常适合在教学中展示‘可解释机器学习’与树结构分裂过程。",
        "visual": "decision",
        "params": [{"key": "max_depth", "label": "最大深度", "min": 1, "max": 8, "step": 1, "value": 4}],
        "badge": "DT"
    },
    "random_forest": {
        "name": "Random Forest",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "集成多个决策树，通过投票获得稳健预测。",
        "principle": "随机森林结合 Bagging 与特征随机抽样，利用多棵树投票降低方差，提高鲁棒性。教学中可用来解释集成学习、过拟合抑制与特征重要性。",
        "visual": "decision",
        "params": [{"key": "n_estimators", "label": "树数量", "min": 10, "max": 200, "step": 10, "value": 80}],
        "badge": "RF"
    },
    "gbm": {
        "name": "GBM",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "梯度提升树家族核心模型，适合复杂非线性分类。",
        "principle": "GBM 按‘前一轮残差’逐步拟合弱学习器，最终形成强模型。它是工业界高频使用的树模型框架，适合用于课堂上解释 Boosting 思想。",
        "visual": "decision",
        "params": [{"key": "n_estimators", "label": "迭代轮数", "min": 20, "max": 200, "step": 10, "value": 80}],
        "badge": "GB"
    },
    "naive_bayes": {
        "name": "Naive Bayes",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "基于条件独立假设的概率分类器，轻量且高效。",
        "principle": "朴素贝叶斯利用贝叶斯公式，在给定条件独立假设后可快速估计类别后验概率。它很适合讲文本分类、小样本建模以及概率推断思维。",
        "visual": "decision",
        "params": [{"key": "var_smoothing", "label": "平滑系数", "min": 0.000000001, "max": 0.1, "step": 0.005, "value": 0.01}],
        "badge": "NB"
    },
    "mlp": {
        "name": "MLP",
        "type": "supervised-classification",
        "category": "分类",
        "summary": "基础神经网络分类模型，适合展示非线性分类边界。",
        "principle": "多层感知机通过多层线性变换与非线性激活实现复杂函数拟合，是深度学习教学中的基础起点。它能直观展示隐藏层规模变化对分类边界的影响。",
        "visual": "decision",
        "params": [{"key": "hidden", "label": "隐藏层神经元", "min": 4, "max": 64, "step": 4, "value": 16}],
        "badge": "MP"
    },
    "linear_regression": {
        "name": "Linear Regression",
        "type": "supervised-regression",
        "category": "回归",
        "summary": "线性预测基准模型，是回归教学最常用起点。",
        "principle": "线性回归通过最小二乘拟合输入与输出之间的线性关系，可用于解释残差、拟合误差、参数估计和泛化能力。",
        "visual": "regression",
        "params": [{"key": "noise", "label": "噪声强度", "min": 1, "max": 30, "step": 1, "value": 12}],
        "badge": "LI"
    },
    "polynomial_regression": {
        "name": "Polynomial Regression",
        "type": "supervised-regression",
        "category": "回归",
        "summary": "通过多项式特征扩展处理非线性回归关系。",
        "principle": "多项式回归通过引入高次项扩展线性模型表达能力，用于近似非线性关系。教学中适合演示‘模型复杂度提升会更贴合训练数据，但可能过拟合’。",
        "visual": "regression",
        "params": [{"key": "degree", "label": "多项式阶数", "min": 2, "max": 8, "step": 1, "value": 3}],
        "badge": "PR"
    },
    "gbr": {
        "name": "Gradient Boosting Regressor",
        "type": "supervised-regression",
        "category": "回归",
        "summary": "梯度提升框架下的回归模型，擅长复杂非线性关系拟合。",
        "principle": "GBR 通过连续拟合残差逐步逼近目标函数，能够处理复杂非线性回归任务。教学中可用它与线性回归形成鲜明对比。",
        "visual": "regression",
        "params": [{"key": "n_estimators", "label": "弱学习器数量", "min": 20, "max": 200, "step": 10, "value": 80}],
        "badge": "GR"
    },
    "svr": {
        "name": "SVR",
        "type": "supervised-regression",
        "category": "回归",
        "summary": "支持向量机在回归任务中的扩展，适用于复杂非线性预测。",
        "principle": "SVR 保留了 SVM 的最大间隔思想，并通过 epsilon 不敏感损失构建回归模型。它适合教学中解释‘分类与回归如何共享同一套核方法框架’。",
        "visual": "regression",
        "params": [{"key": "c", "label": "C", "min": 0.1, "max": 5.0, "step": 0.1, "value": 1.0}],
        "badge": "SR"
    },
}

ORDER = [
    "kmeans", "hierarchical", "dbscan", "pca", "fa", "ae", "gan",
    "logistic_regression", "svm", "decision_tree", "random_forest", "gbm", "naive_bayes", "mlp",
    "linear_regression", "polynomial_regression", "gbr", "svr"
]


MODEL_ALIASES = {
    "kmeans": ["k均值", "k 均值", "聚类"],
    "hierarchical": ["层次聚类", "凝聚聚类", "分裂聚类"],
    "dbscan": ["密度聚类", "dbscan"],
    "pca": ["主成分分析", "降维"],
    "fa": ["因子分析", "因子"],
    "ae": ["自编码器", "autoencoder", "表示学习"],
    "gan": ["生成对抗网络", "cyclegan", "生成模型"],
    "logistic_regression": ["逻辑回归", "logistic"],
    "svm": ["支持向量机", "分类"],
    "decision_tree": ["决策树"],
    "random_forest": ["随机森林"],
    "gbm": ["梯度提升树", "xgboost", "lightgbm", "catboost"],
    "naive_bayes": ["朴素贝叶斯", "贝叶斯"],
    "mlp": ["多层感知机", "神经网络"],
    "linear_regression": ["线性回归"],
    "polynomial_regression": ["多项式回归"],
    "gbr": ["梯度提升回归", "gbr"],
    "svr": ["支持向量回归", "回归"],
}


def model_cards():
    cards = []
    for k in ORDER:
        item = {"slug": k, **MODELS[k]}
        aliases = MODEL_ALIASES.get(k, [])
        item["aliases"] = aliases
        item["search_text"] = " ".join([item.get("name", ""), item.get("summary", ""), item.get("slug", ""), item.get("category", ""), item.get("type", ""), *aliases]).lower()
        cards.append(item)
    return cards


def load_user_data(file_storage):
    if not file_storage:
        return None, None
    try:
        df = pd.read_csv(file_storage)
    except Exception as e:
        return None, f"CSV 读取失败：{e}"
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if num_df.empty or num_df.shape[1] < 2:
        return None, "上传数据至少需要 2 列数值型字段，且不能全部为空。"
    return num_df, None


def _json(fig):
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def _scatter_fig(X, labels=None, title=""):
    fig = go.Figure()
    if labels is None:
        labels = np.zeros(len(X))
    uniq = np.unique(labels)
    for lab in uniq:
        mask = labels == lab
        fig.add_trace(go.Scatter(
            x=X[mask, 0], y=X[mask, 1], mode='markers', name=f'簇/类 {lab}',
            marker=dict(size=10)
        ))
    fig.update_layout(title=title, margin=dict(l=20, r=20, t=40, b=20), template='plotly_white', height=420)
    return fig


def _reg_fig(x, y, y_pred, title=""):
    order = np.argsort(x[:, 0])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x[:, 0], y=y, mode='markers', name='样本点'))
    fig.add_trace(go.Scatter(x=x[order, 0], y=y_pred[order], mode='lines', name='模型拟合'))
    fig.update_layout(title=title, margin=dict(l=20, r=20, t=40, b=20), template='plotly_white', height=420)
    return fig


def _decision_surface(model, X, y, title=""):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 160), np.linspace(y_min, y_max, 160))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig = go.Figure()
    fig.add_trace(go.Contour(x=np.linspace(x_min, x_max, 160), y=np.linspace(y_min, y_max, 160), z=Z,
                             showscale=False, opacity=0.45, contours_coloring='fill'))
    classes = np.unique(y)
    for c in classes:
        mask = y == c
        fig.add_trace(go.Scatter(x=X[mask, 0], y=X[mask, 1], mode='markers', name=f'类别 {c}', marker=dict(size=9)))
    fig.update_layout(title=title, margin=dict(l=20, r=20, t=40, b=20), template='plotly_white', height=420)
    return fig


def _default_unsupervised_data(model_key):
    if model_key == 'dbscan':
        X, _ = make_moons(n_samples=220, noise=0.08, random_state=42)
    else:
        X, _ = make_blobs(n_samples=240, centers=4, n_features=4, cluster_std=1.5, random_state=42)
    return X


def _default_classification_data():
    X, y = make_classification(n_samples=260, n_features=2, n_redundant=0, n_informative=2,
                               n_clusters_per_class=1, class_sep=1.5, random_state=42)
    return X, y


def _default_regression_data(noise=12):
    X = np.linspace(-4, 4, 180).reshape(-1, 1)
    rng = np.random.RandomState(42)
    y = 2.5 * X[:, 0] + 4 + rng.normal(0, noise, size=len(X))
    return X, y


def _deep_demo_line(title, epochs=80):
    e = np.arange(1, epochs + 1)
    loss1 = np.exp(-e / (epochs / 5)) + 0.03 * np.sin(e / 3)
    loss2 = 0.7 * np.exp(-e / (epochs / 4)) + 0.05 * np.cos(e / 4)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=e, y=loss1, mode='lines', name='训练损失'))
    fig.add_trace(go.Scatter(x=e, y=loss2, mode='lines', name='验证/对抗损失'))
    fig.update_layout(title=title, template='plotly_white', height=420, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def python_code_for(model_key, params):
    p = params
    snippets = {
        'kmeans': f"""from sklearn.cluster import KMeans\nmodel = KMeans(n_clusters={int(p.get('n_clusters', 3))}, random_state=42)\nlabels = model.fit_predict(X)""",
        'hierarchical': f"""from sklearn.cluster import AgglomerativeClustering\nmodel = AgglomerativeClustering(n_clusters={int(p.get('n_clusters', 4))})\nlabels = model.fit_predict(X)""",
        'dbscan': f"""from sklearn.cluster import DBSCAN\nmodel = DBSCAN(eps={float(p.get('eps', 0.3))}, min_samples={int(p.get('min_samples', 5))})\nlabels = model.fit_predict(X)""",
        'pca': f"""from sklearn.decomposition import PCA\nmodel = PCA(n_components={int(p.get('n_components', 2))})\nX_new = model.fit_transform(X)""",
        'fa': f"""from sklearn.decomposition import FactorAnalysis\nmodel = FactorAnalysis(n_components={int(p.get('n_components', 2))}, random_state=42)\nX_new = model.fit_transform(X)""",
        'ae': f"""# 教学演示版 AutoEncoder 代码\n# 实际部署建议使用 PyTorch / TensorFlow\nlatent_dim = {int(p.get('latent_dim', 3))}\n# encoder -> bottleneck -> decoder\n# 使用重构误差观察表示学习效果""",
        'gan': f"""# 教学演示版 GAN / CycleGAN 代码\n# 实时训练建议使用 GPU 环境\nepochs = {int(p.get('epochs', 80))}\n# generator_loss, discriminator_loss = train_gan(data, epochs=epochs)""",
        'logistic_regression': f"""from sklearn.linear_model import LogisticRegression\nmodel = LogisticRegression(C={float(p.get('c', 1.0))}, max_iter=1000)\nmodel.fit(X, y)""",
        'svm': f"""from sklearn.svm import SVC\nmodel = SVC(C={float(p.get('c', 1.0))}, kernel='rbf')\nmodel.fit(X, y)""",
        'decision_tree': f"""from sklearn.tree import DecisionTreeClassifier\nmodel = DecisionTreeClassifier(max_depth={int(p.get('max_depth', 4))}, random_state=42)\nmodel.fit(X, y)""",
        'random_forest': f"""from sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier(n_estimators={int(p.get('n_estimators', 80))}, random_state=42)\nmodel.fit(X, y)""",
        'gbm': f"""from sklearn.ensemble import GradientBoostingClassifier\nmodel = GradientBoostingClassifier(n_estimators={int(p.get('n_estimators', 80))}, random_state=42)\nmodel.fit(X, y)""",
        'naive_bayes': f"""from sklearn.naive_bayes import GaussianNB\nmodel = GaussianNB(var_smoothing={float(p.get('var_smoothing', 0.01))})\nmodel.fit(X, y)""",
        'mlp': f"""from sklearn.neural_network import MLPClassifier\nmodel = MLPClassifier(hidden_layer_sizes=({int(p.get('hidden', 16))},), max_iter=1500, random_state=42)\nmodel.fit(X, y)""",
        'linear_regression': f"""from sklearn.linear_model import LinearRegression\nmodel = LinearRegression()\nmodel.fit(X, y)\ny_pred = model.predict(X)""",
        'polynomial_regression': f"""from sklearn.pipeline import Pipeline\nfrom sklearn.preprocessing import PolynomialFeatures\nfrom sklearn.linear_model import LinearRegression\nmodel = Pipeline([('poly', PolynomialFeatures(degree={int(p.get('degree', 3))})), ('lr', LinearRegression())])\nmodel.fit(X, y)""",
        'gbr': f"""from sklearn.ensemble import GradientBoostingRegressor\nmodel = GradientBoostingRegressor(n_estimators={int(p.get('n_estimators', 80))}, random_state=42)\nmodel.fit(X, y)""",
        'svr': f"""from sklearn.svm import SVR\nmodel = SVR(C={float(p.get('c', 1.0))}, kernel='rbf')\nmodel.fit(X, y)""",
    }
    return snippets[model_key]


def build_demo(model_key, params, uploaded_df=None):
    meta = MODELS[model_key]
    params = params or {}

    if model_key in ['kmeans', 'hierarchical', 'dbscan', 'pca', 'fa']:
        X = uploaded_df.to_numpy() if uploaded_df is not None else _default_unsupervised_data(model_key)
        Xs = StandardScaler().fit_transform(X)
        if model_key == 'kmeans':
            model = KMeans(n_clusters=int(params.get('n_clusters', 3)), random_state=42, n_init=10)
            labels = model.fit_predict(Xs)
            vis = PCA(n_components=2).fit_transform(Xs)
            fig = _scatter_fig(vis, labels, 'K-Means 聚类结果（PCA 投影）')
            metric = f"簇数：{len(np.unique(labels))}"
        elif model_key == 'hierarchical':
            model = AgglomerativeClustering(n_clusters=int(params.get('n_clusters', 4)))
            labels = model.fit_predict(Xs)
            vis = PCA(n_components=2).fit_transform(Xs)
            fig = _scatter_fig(vis, labels, '层次聚类结果（PCA 投影）')
            metric = f"簇数：{len(np.unique(labels))}"
        elif model_key == 'dbscan':
            model = DBSCAN(eps=float(params.get('eps', 0.3)), min_samples=int(params.get('min_samples', 5)))
            labels = model.fit_predict(Xs)
            vis = PCA(n_components=2).fit_transform(Xs)
            fig = _scatter_fig(vis, labels, 'DBSCAN 聚类与噪声识别（PCA 投影）')
            metric = f"识别标签数：{len(np.unique(labels))}"
        elif model_key == 'pca':
            n_components = int(params.get('n_components', 2))
            model = PCA(n_components=n_components, random_state=42)
            Z = model.fit_transform(Xs)
            vis = Z[:, :2] if Z.shape[1] >= 2 else np.c_[Z[:, 0], np.zeros(len(Z))]
            fig = _scatter_fig(vis, None, 'PCA 主成分投影')
            metric = f"累计解释方差：{model.explained_variance_ratio_.sum():.3f}"
        else:
            n_components = int(params.get('n_components', 2))
            model = FactorAnalysis(n_components=n_components, random_state=42)
            Z = model.fit_transform(Xs)
            vis = Z[:, :2] if Z.shape[1] >= 2 else np.c_[Z[:, 0], np.zeros(len(Z))]
            fig = _scatter_fig(vis, None, '因子分析潜在空间投影')
            metric = f"因子维度：{Z.shape[1]}"
    elif model_key == 'ae':
        latent_dim = int(params.get('latent_dim', 3))
        fig = _deep_demo_line(f'AutoEncoder 教学演示：潜在维度 = {latent_dim}', epochs=80)
        metric = '说明：当前为课堂演示版损失/重构示意，不进行浏览器端深度训练。'
    elif model_key == 'gan':
        epochs = int(params.get('epochs', 80))
        fig = _deep_demo_line(f'GAN / CycleGAN 教学演示：训练轮数 = {epochs}', epochs=epochs)
        metric = '说明：当前为课堂演示版对抗训练曲线示意，不进行实时图像生成训练。'
    elif model_key in ['logistic_regression', 'svm', 'decision_tree', 'random_forest', 'gbm', 'naive_bayes', 'mlp']:
        if uploaded_df is not None:
            if uploaded_df.shape[1] < 3:
                raise ValueError('分类模型上传数据至少需 3 列数值字段：前两列特征，最后一列类别标签。')
            X = uploaded_df.iloc[:, :-1].to_numpy()
            y = uploaded_df.iloc[:, -1].to_numpy()
            if len(np.unique(y)) < 2:
                raise ValueError('分类模型上传数据的最后一列必须包含至少两个类别。')
            X = StandardScaler().fit_transform(X[:, :2])
        else:
            X, y = _default_classification_data()
        if model_key == 'logistic_regression':
            model = LogisticRegression(C=float(params.get('c', 1.0)), max_iter=1000)
        elif model_key == 'svm':
            model = SVC(C=float(params.get('c', 1.0)), kernel='rbf')
        elif model_key == 'decision_tree':
            model = DecisionTreeClassifier(max_depth=int(params.get('max_depth', 4)), random_state=42)
        elif model_key == 'random_forest':
            model = RandomForestClassifier(n_estimators=int(params.get('n_estimators', 80)), random_state=42)
        elif model_key == 'gbm':
            model = GradientBoostingClassifier(n_estimators=int(params.get('n_estimators', 80)), random_state=42)
        elif model_key == 'naive_bayes':
            model = GaussianNB(var_smoothing=max(float(params.get('var_smoothing', 0.01)), 1e-9))
        else:
            model = MLPClassifier(hidden_layer_sizes=(int(params.get('hidden', 16)),), max_iter=1500, random_state=42)
        model.fit(X, y)
        pred = model.predict(X)
        fig = _decision_surface(model, X, y, f"{meta['name']} 决策边界")
        metric = f"训练集准确率：{accuracy_score(y, pred):.3f}"
    else:
        if uploaded_df is not None:
            if uploaded_df.shape[1] < 2:
                raise ValueError('回归模型上传数据至少需 2 列数值字段：前面为特征，最后一列为目标值。')
            X = uploaded_df.iloc[:, :-1].to_numpy()
            y = uploaded_df.iloc[:, -1].to_numpy()
            X = StandardScaler().fit_transform(X[:, :1])
        else:
            if model_key == 'linear_regression':
                X, y = _default_regression_data(noise=int(params.get('noise', 12)))
            else:
                X = np.linspace(-4, 4, 180).reshape(-1, 1)
                rng = np.random.RandomState(42)
                y = X[:, 0] ** 3 - 4 * X[:, 0] + 6 + rng.normal(0, 8, size=len(X))
        if model_key == 'linear_regression':
            model = LinearRegression()
        elif model_key == 'polynomial_regression':
            model = Pipeline([('poly', PolynomialFeatures(degree=int(params.get('degree', 3)))), ('lr', LinearRegression())])
        elif model_key == 'gbr':
            model = GradientBoostingRegressor(n_estimators=int(params.get('n_estimators', 80)), random_state=42)
        else:
            model = SVR(C=float(params.get('c', 1.0)), kernel='rbf')
        model.fit(X, y)
        y_pred = model.predict(X)
        fig = _reg_fig(X, y, y_pred, f"{meta['name']} 回归拟合")
        metric = f"训练集 R²：{r2_score(y, y_pred):.3f}"

    return {
        'figure': _json(fig),
        'code': python_code_for(model_key, params),
        'metric': metric,
        'message': '已生成可视化结果。' if uploaded_df is None else '已根据上传数据生成可视化结果。'
    }
