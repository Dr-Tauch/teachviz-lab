import json
import os
import urllib.error
import urllib.request
from flask import Blueprint, render_template, request, jsonify
from .ml_engine import MODELS, model_cards, build_demo, load_user_data

bp = Blueprint('main', __name__)


QWEN_BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
QWEN_MODEL = 'qwen-plus'



HOME_CN_NAME = {
    'kmeans': 'K 均值聚类',
    'hierarchical': '层次聚类',
    'dbscan': 'DBSCAN 密度聚类',
    'pca': '主成分分析',
    'fa': '因子分析',
    'ae': '自编码器',
    'gan': '生成对抗网络',
    'logistic_regression': '逻辑回归',
    'svm': '支持向量机',
    'decision_tree': '决策树',
    'random_forest': '随机森林',
    'gbm': '梯度提升树',
    'naive_bayes': '朴素贝叶斯',
    'mlp': '多层感知机',
    'linear_regression': '线性回归',
    'polynomial_regression': '多项式回归',
    'gbr': '梯度提升回归',
    'svr': '支持向量回归',
}

HOME_EN_NAME = {
    'kmeans': 'K-Means',
    'hierarchical': 'Hierarchical Clustering',
    'dbscan': 'DBSCAN',
    'pca': 'PCA',
    'fa': 'Factor Analysis',
    'ae': 'Autoencoder',
    'gan': 'GAN / CycleGAN',
    'logistic_regression': 'Logistic Regression',
    'svm': 'Support Vector Machine',
    'decision_tree': 'Decision Tree',
    'random_forest': 'Random Forest',
    'gbm': 'Gradient Boosting Machine',
    'naive_bayes': 'Naive Bayes',
    'mlp': 'Multilayer Perceptron',
    'linear_regression': 'Linear Regression',
    'polynomial_regression': 'Polynomial Regression',
    'gbr': 'Gradient Boosting Regressor',
    'svr': 'Support Vector Regression',
}

HOME_BEGINNER_SUMMARY = {
    'kmeans': '把相近的数据自动分组，适合入门理解聚类。',
    'hierarchical': '按层次逐步合并或拆分数据，便于观察聚类过程。',
    'dbscan': '按密度识别簇和离群点，适合观察不规则类别。',
    'pca': '把高维数据压缩到低维空间，方便可视化观察。',
    'fa': '用少量潜在因子解释多个变量的共同变化。',
    'ae': '先压缩再还原数据，学习更紧凑的特征表示。',
    'gan': '通过对抗学习生成更接近真实分布的新数据。',
    'logistic_regression': '概率分类入门模型。',
    'svm': '寻找最大间隔分界线。',
    'decision_tree': '逐步判断并完成分类。',
    'random_forest': '多棵树投票，结果更稳。',
    'gbm': '不断修正前面错误，逐步提升分类效果。',
    'naive_bayes': '根据特征概率判断类别，计算简单直观。',
    'mlp': '基础神经网络模型，可学习复杂分类边界。',
    'linear_regression': '用直线描述变量关系，是回归入门模型。',
    'polynomial_regression': '用高次项拟合弯曲的非线性关系。',
    'gbr': '逐步叠加弱回归器，拟合复杂数值变化。',
    'svr': '把支持向量机用于连续数值预测。',
}

HOME_ICON_MAP = {
    'linear_regression': 'icons/linear_regression.png',
    'logistic_regression': 'icons/logistic_regression.png',
    'dbscan': 'icons/dbscan.png',
    'svr': 'icons/svr.png',
    'decision_tree': 'icons/decision_tree.png',
    'hierarchical': 'icons/hierarchical.png',
    'random_forest': 'icons/random_forest.png',
    'naive_bayes': 'icons/naive_bayes.png',
    'mlp': 'icons/mlp.png',
    'gbm': 'icons/gbm.png',
    'gbr': 'icons/gbr.png',
    'fa': 'icons/fa.png',
    'polynomial_regression': 'icons/polynomial_regression.png',
    'ae': 'icons/ae.png',
    'kmeans': 'icons/kmeans.png',
    'svm': 'icons/svm.png',
    'pca': 'icons/pca.png',
    'gan': 'icons/gan.png',
}

HOME_GROUP_LABELS = {
    '聚类模型': '帮助初学者观察数据如何按相似性自动分组。',
    '降维模型': '把复杂高维数据投影到更容易观察和理解的空间中。',
    '深度特征学习模型': '通过神经网络自动提取更紧凑、更有代表性的特征。',
    '生成式模型': '学习数据分布后生成新样本，适合理解生成学习思想。',
    '分类模型': '根据已有标签判断样本属于哪一类，是监督学习最常见的任务。',
    '回归模型': '预测连续数值，适合观察模型如何拟合变化趋势。',
}


def build_home_sections():
    grouped = grouped_models()
    big_categories = [
        {
            'title': '无监督学习模型',
            'desc': '不依赖标签数据，重点帮助学生观察数据中的潜在结构、相似关系与隐藏特征。',
            'subgroups': [
                {'title': name, 'count': len(items)} for name, items in grouped['unsupervised'].items() if items
            ],
        },
        {
            'title': '监督学习模型',
            'desc': '利用带标签数据学习输入与输出之间的关系，适合讲解分类与回归任务。',
            'subgroups': [
                {'title': name, 'count': len(items)} for name, items in grouped['supervised'].items() if items
            ],
        },
    ]

    def pack_items(items):
        packed = []
        for item in items:
            slug = item['slug']
            packed.append({
                'slug': slug,
                'cn_name': HOME_CN_NAME.get(slug, item['name']),
                'en_name': HOME_EN_NAME.get(slug, item['name']),
                'summary': HOME_BEGINNER_SUMMARY.get(slug, item['summary']),
                'icon': HOME_ICON_MAP.get(slug, ''),
            })
        return packed

    sections = []
    unsup = grouped['unsupervised']
    sup = grouped['supervised']

    if unsup.get('聚类模型'):
        sections.append({
            'layout': 'standard',
            'big_title': '无监督学习模型',
            'subgroup_title': '聚类模型',
            'subgroup_desc': HOME_GROUP_LABELS.get('聚类模型', ''),
            'items': pack_items(unsup['聚类模型']),
            'grid_class': 'compact-grid-clustering',
        })

    triple_groups = []
    for subgroup_title in ['降维模型', '深度特征学习模型', '生成式模型']:
        items = unsup.get(subgroup_title, [])
        if items:
            triple_groups.append({
                'subgroup_title': subgroup_title,
                'subgroup_desc': HOME_GROUP_LABELS.get(subgroup_title, ''),
                'items': pack_items(items),
            })
    if triple_groups:
        sections.append({
            'layout': 'triple-subgroups',
            'big_title': '无监督学习模型',
            'triples': triple_groups,
        })

    if sup.get('分类模型'):
        sections.append({
            'layout': 'standard',
            'big_title': '监督学习模型',
            'subgroup_title': '分类模型',
            'subgroup_desc': HOME_GROUP_LABELS.get('分类模型', ''),
            'items': pack_items(sup['分类模型']),
            'grid_class': 'compact-grid-classification',
        })

    if sup.get('回归模型'):
        sections.append({
            'layout': 'standard',
            'big_title': '监督学习模型',
            'subgroup_title': '回归模型',
            'subgroup_desc': HOME_GROUP_LABELS.get('回归模型', ''),
            'items': pack_items(sup['回归模型']),
            'grid_class': 'compact-grid-regression',
        })

    return big_categories, sections
MENU_NAME_CN = {
    'kmeans': 'K 均值聚类',
    'hierarchical': '层次聚类',
    'dbscan': 'DBSCAN 密度聚类',
    'pca': '主成分分析',
    'fa': '因子分析',
    'ae': '自编码器',
    'gan': '生成对抗网络 / CycleGAN',
    'logistic_regression': '逻辑回归',
    'svm': '支持向量机',
    'decision_tree': '决策树',
    'random_forest': '随机森林',
    'gbm': '梯度提升树',
    'naive_bayes': '朴素贝叶斯',
    'mlp': '多层感知机',
    'linear_regression': '线性回归',
    'polynomial_regression': '多项式回归',
    'gbr': '梯度提升回归',
    'svr': '支持向量回归',
}


def grouped_models():
    cards = model_cards()
    enriched = []
    for m in cards:
        item = dict(m)
        item['nav_name'] = MENU_NAME_CN.get(item['slug'], item['name'])
        enriched.append(item)
    unsupervised = [m for m in enriched if m['type'] == 'unsupervised']
    supervised = [m for m in enriched if m['type'] != 'unsupervised']
    return {
        'unsupervised': {
            '聚类模型': [m for m in unsupervised if m['category'] == '聚类'],
            '降维模型': [m for m in unsupervised if m['category'] == '降维'],
            '深度特征学习模型': [m for m in unsupervised if m['category'] == '深度特征学习'],
            '生成式模型': [m for m in unsupervised if m['category'] == '生成式学习'],
        },
        'supervised': {
            '分类模型': [m for m in supervised if m['category'] == '分类'],
            '回归模型': [m for m in supervised if m['category'] == '回归'],
        },
    }


MODEL_DETAIL_APPENDIX = {
    'kmeans': '从初学者角度看，K 均值最重要的问题是“为什么要先指定 K 值”。当 K 较小时，不同类别的数据可能被粗略地合并到一起；当 K 较大时，同一类数据又可能被切分得过细。课堂展示时可以先固定数据集，再缓慢增大 K 值，让学生观察簇中心数量、样本归属和图表颜色分区如何变化，从而建立“模型复杂度”与“划分精细程度”的直观联系。',
    'hierarchical': '层次聚类的教学价值在于它不只是给出最终分组，还提供了“从样本到簇结构逐步形成”的过程。初学者可以把它理解为先看局部相似，再逐层扩大范围。讲解时可以强调：不同层次截断位置会得到不同簇数，因此层次聚类非常适合帮助学生理解“聚类结果并不是唯一的，而是依赖分析尺度”的思想。',
    'dbscan': 'DBSCAN 对初学者最有启发的地方，是它把“聚类”与“异常点识别”结合在了一起。eps 增大时，一个点更容易把周围点视为邻居，簇往往变大；min_samples 增大时，形成核心点会更严格，噪声点也可能变多。课堂上可以引导学生观察：参数变化并不只是改变簇数，还会改变哪些点被认为是离群点。',
    'pca': 'PCA 非常适合用于解释“高维数据为什么还能被压缩”。初学者可以把主成分理解成“最能代表数据整体变化趋势的新坐标轴”。当主成分数减少时，图表会更简洁，但也可能丢失信息；当主成分数增加时，保留的信息更多，但展示会更复杂。教学时常用“方差贡献率”帮助学生理解保留信息与降维简洁性之间的平衡。',
    'fa': '因子分析更强调“背后是否有看不见的共同因素在起作用”。对于初学者，可以把它想象成：表面上有很多观测变量，但它们背后可能只由少数潜在因素驱动。与 PCA 相比，FA 更像是在寻找“隐藏解释变量”。因此它特别适合和问卷分析、多指标评价、心理测量等案例结合讲解。',
    'ae': '自编码器虽然属于深度学习模型，但教学时不必一开始就陷入复杂的网络细节。可以先从“输入一份数据，经过压缩后再尽量还原出来”这个思路出发，帮助学生建立“编码—解码—重构误差”的主线。潜在维度越小，压缩越强，信息损失风险越大；潜在维度越大，重构往往更容易，但学习到的表示可能不够紧凑。',
    'gan': 'GAN 与 CycleGAN 的教学重点通常不是一步一步手写训练过程，而是帮助学生理解“生成器”和“判别器”之间的对抗关系。生成器努力骗过判别器，判别器努力识别真假，两者共同推动模型逼近真实数据分布。对于初学者，最重要的是知道：训练轮数变化会影响损失曲线和收敛稳定性，但并不意味着轮数越多，生成效果就一定越好。',
    'logistic_regression': '逻辑回归的入门价值很高，因为它把“线性组合”变成了“分类概率”。课堂上可以强调：C 值越大，模型对训练数据的拟合通常更积极，决策边界可能更贴近样本；C 值较小时，正则化更强，边界更平滑。它很适合作为线性分类、概率输出和正则化思想的第一个范例。',
    'svm': 'SVM 的关键教学点是“最大间隔”。对初学者而言，不必先从拉格朗日乘子讲起，而可以先通过可视化解释：模型希望在不同类别之间找到一条尽可能安全、间隔尽可能大的分界。C 值越大，模型越在意训练样本分类正确；C 值越小，模型更强调边界平滑和泛化。核方法则说明：即使原空间中分不开，也可以通过映射后再分。',
    'decision_tree': '决策树特别适合教学，因为它几乎可以直接翻译成一连串“如果……那么……”的规则。最大深度越大，树可以分得更细，边界也更复杂；但深度过大时容易过拟合。可以引导学生观察：随着深度增加，图表中的分割块会变得越来越碎，从而直观理解模型复杂度与泛化风险。',
    'random_forest': '随机森林的核心思想是“让很多棵不完全相同的树一起投票”。初学者可以先理解：单棵树容易受数据扰动影响，而多棵树综合后结果更稳。树数量增多时，整体预测通常更稳定，但训练与展示开销也会增大。课堂中可把它作为 Bagging、随机采样和集成学习思想的典型例子。',
    'gbm': '梯度提升树适合用来解释“模型如何一轮一轮纠正自己的错误”。每一轮新树都在尝试弥补前面模型还没拟合好的部分，因此随着迭代轮数增加，边界会逐渐变得更精细。对初学者要特别强调：Boosting 很强大，但迭代过多也可能导致对训练数据学得过细。',
    'naive_bayes': '朴素贝叶斯虽然建立在较强的条件独立假设上，但它的教学意义很大，因为它能很好地训练学生用概率视角思考分类问题。平滑参数的作用在于避免某些概率因为样本太少而退化到极端值。它很适合作为概率分类、先验概率和后验概率的入门模型。',
    'mlp': '多层感知机是理解神经网络的第一站。初学者可以把它看作多层线性变换和激活函数的组合，从而逐步拟合更复杂的非线性边界。隐藏层神经元数量增加后，模型表达能力增强，边界也会更灵活；但模型更复杂并不必然更好，也可能更难训练、更容易过拟合。',
    'linear_regression': '线性回归是几乎所有监督学习课程的起点。教学时可以从“画一条尽量贴近散点的直线”出发，引出残差、最小二乘和拟合误差。噪声越大，散点越分散，拟合线与样本点之间的偏差通常越明显。它非常适合帮助初学者建立“预测—误差—参数估计”的基础概念。',
    'polynomial_regression': '多项式回归可以让学生直观看到：同样是线性模型框架，只要增加特征变换，也能拟合非线性关系。阶数越高，曲线越灵活，越容易贴合训练样本，但也越可能在局部产生剧烈波动。它是讲解欠拟合、合适拟合和过拟合最直观的教学案例之一。',
    'gbr': '梯度提升回归与分类版 GBM 的思路一致，都是不断拟合前一轮的残差。弱学习器数量增多后，拟合曲线会更能跟随复杂趋势，但也更容易把噪声当成规律学进去。教学时可以把它与线性回归并排展示，让学生一眼看出“简单模型”和“复杂非线性模型”的差别。',
    'svr': 'SVR 体现了 SVM 思想在回归问题中的延伸。它不要求每个点都被精确穿过，而是允许模型在一个可接受误差范围内保持平稳，这就是 epsilon 不敏感损失的核心直觉。C 值增大时，模型通常会更努力贴近样本；C 值减小时，曲线往往更平滑。它很适合帮助学生理解核方法不仅能做分类，也能做回归。',
}


def grouped_models():
    cards = model_cards()
    enriched = []
    for m in cards:
        item = dict(m)
        item['nav_name'] = MENU_NAME_CN.get(item['slug'], item['name'])
        enriched.append(item)
    unsupervised = [m for m in enriched if m['type'] == 'unsupervised']
    supervised = [m for m in enriched if m['type'] != 'unsupervised']
    return {
        'unsupervised': {
            '聚类模型': [m for m in unsupervised if m['category'] == '聚类'],
            '降维模型': [m for m in unsupervised if m['category'] == '降维'],
            '深度特征学习模型': [m for m in unsupervised if m['category'] == '深度特征学习'],
            '生成式模型': [m for m in unsupervised if m['category'] == '生成式学习'],
        },
        'supervised': {
            '分类模型': [m for m in supervised if m['category'] == '分类'],
            '回归模型': [m for m in supervised if m['category'] == '回归'],
        },
    }


def enrich_model_for_detail(slug, meta):
    model = {'slug': slug, **meta}
    model['name'] = HOME_CN_NAME.get(slug, meta.get('name', ''))
    model['summary'] = HOME_BEGINNER_SUMMARY.get(slug, meta.get('summary', ''))
    model['en_name'] = HOME_EN_NAME.get(slug, meta.get('name', ''))
    param_lines = []
    for p in meta.get('params', []):
        param_lines.append(f"- {p['label']}：默认值为 {p['value']}，调小通常会让模型更保守或更平滑，调大则常常会让模型划分更细、表达更强，但也更可能引入过拟合或噪声敏感问题。")
    appendix = MODEL_DETAIL_APPENDIX.get(slug, '')
    base = meta.get('principle', '')
    model['principle'] = (
        f"{base}\n"
        f"从课堂教学角度看，{model['name']} 最适合通过‘先观察图，再调参数，再对照代码’的方式来理解。学生不必一开始就记住复杂公式，而应该先弄清楚这个模型解决什么问题、输入输出分别是什么、可视化图表中的点、线、簇、边界或曲线各代表什么。\n"
        f"参数理解建议：" + "".join(param_lines) + "\n"
        f"课堂演示建议：可以先使用系统默认数据生成一次图表，让学生形成初始印象；随后只改动一个参数，观察图表变化；最后再上传本地 CSV 数据，比较同一模型在不同数据分布下的表现差异。这样可以帮助学生同时理解模型原理、参数意义和数据特征之间的联系。\n"
        f"代码阅读建议：重点关注创建模型对象时的参数设置、fit 或 fit_predict 的调用位置，以及最终用于绘图的数据变量。比赛展示时，可以强调网站把‘图形、参数、代码、原理’放在同一页面，目的就是帮助初学者建立从概念到实现的完整认知链条。\n"
        f"{appendix}"
    )
    return model

@bp.app_context_processor
def inject_global_models():
    return {"models": model_cards(), "nav_models": grouped_models()}


@bp.route('/')
def home():
    home_categories, home_sections = build_home_sections()
    return render_template('index.html', home_categories=home_categories, home_sections=home_sections)


@bp.route('/model/<slug>')
def model_detail(slug):
    if slug not in MODELS:
        return '模型不存在', 404
    meta = MODELS[slug]
    return render_template('detail.html', model=enrich_model_for_detail(slug, meta))


@bp.route('/api/models')
def api_models():
    return jsonify(model_cards())


@bp.route('/api/model/<slug>/demo', methods=['POST'])
def api_demo(slug):
    if slug not in MODELS:
        return jsonify({'error': '模型不存在'}), 404
    params = {}
    uploaded_df = None
    try:
        if request.content_type and 'multipart/form-data' in request.content_type:
            params_str = request.form.get('params', '{}')
            params = json.loads(params_str)
            file = request.files.get('file')
            if file and file.filename:
                uploaded_df, err = load_user_data(file)
                if err:
                    return jsonify({'error': err}), 400
        else:
            body = request.get_json(force=True, silent=True) or {}
            params = body.get('params', {})
        return jsonify(build_demo(slug, params, uploaded_df))
    except Exception as e:
        return jsonify({'error': str(e)}), 400


def _resolve_ai_config():
    api_key = (
        os.getenv('DASHSCOPE_API_KEY')
        or os.getenv('TEACHVIZ_AI_API_KEY')
        or ''
    ).strip()
    api_base = (
        os.getenv('DASHSCOPE_COMPATIBLE_BASE_URL')
        or os.getenv('TEACHVIZ_AI_BASE_URL')
        or QWEN_BASE_URL
    ).strip()
    api_model = (
        os.getenv('DASHSCOPE_MODEL')
        or os.getenv('TEACHVIZ_AI_MODEL')
        or QWEN_MODEL
    ).strip()
    return api_key, api_base, api_model


@bp.route('/api/chat', methods=['POST'])
def api_chat():
    body = request.get_json(force=True, silent=True) or {}
    user_text = (body.get('message') or '').strip()
    history = body.get('history') or []
    if not user_text:
        return jsonify({'error': '消息不能为空'}), 400

    api_key, api_base, api_model = _resolve_ai_config()
    if not api_key:
        return jsonify({
            'error': '尚未配置通义千问 API Key。请在项目根目录 .env 中设置 DASHSCOPE_API_KEY=你的Key 后重启网站。'
        }), 400

    messages = [{
        'role': 'system',
        'content': (
            '你是“机器学习可视化教学助手”。回答要求：'
            '1. 使用简洁准确的中文；'
            '2. 优先面向数据挖掘与机器学习课程课堂讲解；'
            '3. 先给核心结论，再给参数、适用场景或课堂演示建议；'
            '4. 涉及公式时尽量用易讲解的自然语言表达。'
        )
    }]
    for item in history[-6:]:
        role = item.get('role')
        content = (item.get('content') or '').strip()
        if role in {'user', 'assistant'} and content:
            messages.append({'role': role, 'content': content})
    messages.append({'role': 'user', 'content': user_text})

    payload = {
        'model': api_model,
        'messages': messages,
        'temperature': 0.7,
        'max_tokens': 900,
    }

    req = urllib.request.Request(
        api_base,
        data=json.dumps(payload).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
        },
        method='POST',
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode('utf-8')
        data = json.loads(raw)
        reply = (
            data.get('choices', [{}])[0]
            .get('message', {})
            .get('content')
        ) or '模型返回为空，请检查模型名称或账户配额。'
        return jsonify({'reply': reply, 'model': api_model})
    except urllib.error.HTTPError as e:
        detail = e.read().decode('utf-8', errors='ignore')
        return jsonify({'error': f'通义千问接口调用失败（HTTP {e.code}）：{detail[:500]}'}), 502
    except Exception as e:
        return jsonify({'error': f'通义千问接口调用失败：{str(e)}'}), 502
