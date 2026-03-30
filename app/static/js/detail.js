const detailShell = document.querySelector('.detail-shell');
if (detailShell) {
  const slug = detailShell.dataset.modelSlug;
  const meta = JSON.parse(detailShell.dataset.modelMeta || '{}');
  const paramContainer = document.getElementById('param-container');
  const chartArea = document.getElementById('chart-area');
  const codeBlock = document.getElementById('code-block');
  const metricBox = document.getElementById('metric-box');
  const chartMessage = document.getElementById('chart-message');
  const fileInput = document.getElementById('csv-file');

  function buildParamUI() {
    paramContainer.innerHTML = '';
    (meta.params || []).forEach(p => {
      const wrap = document.createElement('div');
      wrap.className = 'param-item';
      wrap.innerHTML = `
        <div class="param-top"><label>${p.label}</label><span id="val-${p.key}">${p.value}</span></div>
        <input type="range" id="param-${p.key}" min="${p.min}" max="${p.max}" step="${p.step}" value="${p.value}" />
      `;
      paramContainer.appendChild(wrap);
      wrap.querySelector('input').addEventListener('input', e => {
        wrap.querySelector(`#val-${p.key}`).textContent = e.target.value;
      });
    });
  }

  function getParams() {
    const params = {};
    (meta.params || []).forEach(p => {
      params[p.key] = document.getElementById(`param-${p.key}`).value;
    });
    return params;
  }

  function resetParams() {
    (meta.params || []).forEach(p => {
      const el = document.getElementById(`param-${p.key}`);
      if (el) {
        el.value = p.value;
        document.getElementById(`val-${p.key}`).textContent = p.value;
      }
    });
  }

  function escapeHtml(text) {
    return String(text || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightCurrentParams(code, currentParams) {
    let html = escapeHtml(code);
    (meta.params || []).forEach(p => {
      const rawValue = currentParams[p.key];
      if (rawValue === undefined || rawValue === null || rawValue === '') return;
      const safeValue = escapeHtml(String(rawValue));
      const escaped = safeValue.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const re = new RegExp(`(^|[^\\w.])(${escaped})(?=[^\\w.]|$)`);
      html = html.replace(re, (m, prefix, value) => `${prefix}<span class="code-param-highlight">${value}</span>`);
    });
    return html;
  }

  async function generate() {
    const currentParams = getParams();
    if (chartMessage) chartMessage.textContent = '正在生成图表，请稍候...';
    const file = fileInput.files?.[0];
    try {
      let res;
      if (file) {
        const fd = new FormData();
        fd.append('file', file);
        fd.append('params', JSON.stringify(currentParams));
        res = await fetch(`/api/model/${slug}/demo`, { method: 'POST', body: fd });
      } else {
        res = await fetch(`/api/model/${slug}/demo`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ params: currentParams })
        });
      }
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || '生成失败');
      const fig = JSON.parse(data.figure);
      fig.layout = fig.layout || {};
      fig.layout.autosize = true;
      fig.layout.margin = fig.layout.margin || { l: 18, r: 18, t: 36, b: 18 };
      await Plotly.newPlot(chartArea, fig.data, fig.layout, { responsive: true, displayModeBar: false });
      requestAnimationFrame(() => Plotly.Plots.resize(chartArea));
      codeBlock.innerHTML = highlightCurrentParams(data.code, currentParams);
      metricBox.textContent = data.metric;
      if (chartMessage) chartMessage.textContent = data.message || '图表已生成';
    } catch (err) {
      chartArea.innerHTML = '';
      codeBlock.textContent = '# 生成失败';
      metricBox.textContent = '不可视化';
      if (chartMessage) chartMessage.textContent = `当前上传数据无法应用该模型或参数组合：${err.message}`;
    }
  }

  buildParamUI();
  document.getElementById('generate-btn-2')?.addEventListener('click', generate);
  document.getElementById('reset-btn')?.addEventListener('click', resetParams);
  window.addEventListener('resize', () => { if (chartArea && chartArea.data) Plotly.Plots.resize(chartArea); });
  generate();
}
