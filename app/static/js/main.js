const searchInput = document.getElementById('global-search');
const searchResults = document.getElementById('search-results');
const themeToggle = document.getElementById('theme-toggle');
function updateThemeToggleLabel(theme) {
  if (!themeToggle) return;
  const isDark = theme === 'dark';
  themeToggle.textContent = isDark ? '日间模式' : '夜间模式';
  themeToggle.setAttribute('aria-label', isDark ? '切换到日间模式' : '切换到夜间模式');
  themeToggle.setAttribute('title', isDark ? '切换到日间模式' : '切换到夜间模式');
}
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('teachviz-theme', theme);
  updateThemeToggleLabel(theme);
}
(function initTheme() { applyTheme(localStorage.getItem('teachviz-theme') || 'light'); })();
themeToggle?.addEventListener('click', () => { const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark'; applyTheme(next); });
function normalizeText(text) { return String(text || '').toLowerCase().replace(/[-_]/g, ' ').trim(); }
function renderSearch(items) {
  if (!searchResults) return;
  if (!items.length) { searchResults.innerHTML = '<div class="search-item">未找到匹配模型</div>'; searchResults.style.display = 'block'; return; }
  searchResults.innerHTML = items.map(item => `<a class="search-item" href="/model/${item.slug}"><div>${item.name}</div><small>${item.type === 'unsupervised' ? '无监督学习模型' : '监督学习模型'} · ${item.category}</small></a>`).join('');
  searchResults.style.display = 'block';
}
function filterModels(q) {
  const query = normalizeText(q);
  return (window.MODEL_INDEX || []).filter(item => normalizeText(item.search_text || [item.name, item.summary, item.slug, item.category, item.type, ...(item.aliases || [])].join(' ')).includes(query)).slice(0, 8);
}
searchInput?.addEventListener('input', (e) => { const q = e.target.value.trim(); if (!q) { searchResults.style.display = 'none'; return; } renderSearch(filterModels(q)); });
searchInput?.addEventListener('keydown', (e) => { if (e.key !== 'Enter') return; const matched = filterModels(e.target.value.trim()); if (matched.length) location.href = `/model/${matched[0].slug}`; });
document.addEventListener('click', (e) => { if (!e.target.closest('.search-wrap') && searchResults) searchResults.style.display = 'none'; });


const filterButtons = Array.from(document.querySelectorAll('.home-side-filter-btn'));
const modelCards = Array.from(document.querySelectorAll('.model-strip-card[data-model-group]'));

function applyModelHighlight(groupName) {
  if (!filterButtons.length || !modelCards.length) return;
  const hasActive = Boolean(groupName);
  filterButtons.forEach((btn) => {
    const active = btn.dataset.filterGroup === groupName;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  modelCards.forEach((card) => {
    const match = card.dataset.modelGroup === groupName;
    card.classList.toggle('is-highlight', hasActive && match);
    card.classList.toggle('is-dim', hasActive && !match);
  });
}

if (filterButtons.length && modelCards.length) {
  let hoveredGroup = '';
  const setHoveredGroup = (group) => {
    hoveredGroup = group || '';
    applyModelHighlight(hoveredGroup);
  };

  filterButtons.forEach((btn) => {
    const group = btn.dataset.filterGroup || '';
    btn.addEventListener('mouseenter', () => setHoveredGroup(group));
    btn.addEventListener('mouseleave', () => {
      if (hoveredGroup === group) setHoveredGroup('');
    });
    btn.addEventListener('focus', () => setHoveredGroup(group));
    btn.addEventListener('blur', () => {
      if (hoveredGroup === group) setHoveredGroup('');
    });
  });
}
