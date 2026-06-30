const tabs = document.querySelectorAll('.tab');
const panels = {
  overview: document.getElementById('panel-overview'),
  predict: document.getElementById('panel-predict'),
  watchlist: document.getElementById('panel-watchlist'),
  model: document.getElementById('panel-model'),
};

tabs.forEach(tab => {
  tab.addEventListener('click', () => {
    tabs.forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    Object.values(panels).forEach(p => p.classList.add('hidden'));
    panels[tab.dataset.tab].classList.remove('hidden');
    if (tab.dataset.tab === 'watchlist') loadWatchlist();
    if (tab.dataset.tab === 'model') loadModelInfo();
  });
});

function fmtPct(x){ return (x*100).toFixed(1) + '%'; }

async function loadOverview(){
  try{
    const res = await fetch('/api/dataset-stats');
    const d = await res.json();

    document.getElementById('statTotal').textContent = d.total_customers.toLocaleString();
    document.getElementById('statChurn').textContent = fmtPct(d.churn_rate);
    document.getElementById('statTenure').textContent = d.avg_tenure + ' mo';
    document.getElementById('statCharge').textContent = '$' + d.avg_monthly_charges;

    renderBars('contractBars', d.churn_by_contract);
    renderBars('internetBars', d.churn_by_internet);
    renderHistogram('tenureHist', d.tenure_distribution);

    setStatus(true);
  }catch(e){
    setStatus(false);
    console.error(e);
  }
}

function setStatus(ok){
  const pill = document.getElementById('statusPill');
  const text = document.getElementById('statusText');
  if(ok){
    text.textContent = 'Model online';
    pill.querySelector('.dot').style.background = '#35d9a8';
  } else {
    text.textContent = 'Model unavailable';
    pill.querySelector('.dot').style.background = '#ff5d3a';
  }
}

function renderBars(containerId, obj){
  const el = document.getElementById(containerId);
  el.innerHTML = '';
  const max = Math.max(...Object.values(obj), 0.001);
  Object.entries(obj).sort((a,b)=>b[1]-a[1]).forEach(([label, val]) => {
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `
      <span class="bar-label">${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(val/max*100).toFixed(1)}%"></div></div>
      <span class="bar-pct">${fmtPct(val)}</span>
    `;
    el.appendChild(row);
  });
}

function renderHistogram(containerId, arr){
  const el = document.getElementById(containerId);
  el.innerHTML = '';
  const labels = ['0-12','13-24','25-36','37-48','49-60','61-72'];
  const max = Math.max(...arr, 1);
  arr.forEach((v, i) => {
    const col = document.createElement('div');
    col.className = 'hist-col';
    const h = Math.max(4, (v/max*120));
    col.innerHTML = `<div class="hist-bar" style="height:${h}px" title="${v} customers"></div><span class="hist-label">${labels[i] || i}</span>`;
    el.appendChild(col);
  });
}

// ---- Predict ----
document.getElementById('predictForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const form = e.target;
  const data = Object.fromEntries(new FormData(form).entries());

  const btn = form.querySelector('button');
  const originalText = btn.textContent;
  btn.textContent = 'Predicting…';
  btn.disabled = true;

  try{
    const res = await fetch('/api/predict', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify(data)
    });
    const result = await res.json();
    showResult(result);
  }catch(err){
    console.error(err);
  }finally{
    btn.textContent = originalText;
    btn.disabled = false;
  }
});

function showResult(result){
  document.getElementById('resultEmpty').classList.add('hidden');
  const body = document.getElementById('resultBody');
  body.classList.remove('hidden');

  const pct = result.churn_probability * 100;
  document.getElementById('gaugeValue').textContent = pct.toFixed(1) + '%';

  const circumference = 283; // approx path length used in dasharray
  const arc = document.getElementById('gaugeArc');
  arc.setAttribute('stroke-dasharray', `${(pct/100*circumference).toFixed(1)} ${circumference}`);

  const colors = {Low:'#35d9a8', Medium:'#ffc857', High:'#ff5d3a'};
  arc.setAttribute('stroke', colors[result.risk_level] || '#ff5d3a');

  const badge = document.getElementById('riskBadge');
  badge.textContent = result.risk_level + ' Risk';
  badge.className = 'risk-badge ' + result.risk_level.toLowerCase();

  const notes = {
    Low: 'This customer shows healthy engagement signals. Standard retention touchpoints are sufficient.',
    Medium: 'Some warning signs present. Consider a proactive check-in or loyalty offer.',
    High: 'Strong churn signals detected. Recommend immediate retention outreach and support escalation.',
  };
  document.getElementById('resultNote').textContent = notes[result.risk_level] || '';
}

// ---- Watchlist ----
let watchlistLoaded = false;
async function loadWatchlist(){
  if(watchlistLoaded) return;
  try{
    const res = await fetch('/api/high-risk-customers');
    const rows = await res.json();
    const tbody = document.getElementById('watchlistBody');
    tbody.innerHTML = '';
    rows.forEach(r => {
      const pct = r.churn_probability * 100;
      let level = 'low';
      if(pct >= 70) level = 'high'; else if(pct >= 40) level = 'medium';
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${r.customer_id}</td>
        <td>${r.tenure_months} mo</td>
        <td>$${r.monthly_charges.toFixed(2)}</td>
        <td>${r.contract_type}</td>
        <td>${r.satisfaction_score}</td>
        <td>${r.num_support_tickets}</td>
        <td><span class="risk-chip ${level}">${pct.toFixed(1)}%</span></td>
      `;
      tbody.appendChild(tr);
    });
    watchlistLoaded = true;
  }catch(e){ console.error(e); }
}

// ---- Model ----
let modelLoaded = false;
async function loadModelInfo(){
  if(modelLoaded) return;
  try{
    const res = await fetch('/api/metadata');
    const meta = await res.json();

    document.getElementById('bestModelTag').textContent = meta.best_model;
    const best = meta.results[meta.best_model];

    const metricsGrid = document.getElementById('metricsGrid');
    metricsGrid.innerHTML = '';
    const labels = {accuracy:'Accuracy', precision:'Precision', recall:'Recall', f1:'F1 Score', roc_auc:'ROC AUC'};
    Object.entries(labels).forEach(([k, label]) => {
      const box = document.createElement('div');
      box.className = 'metric-box';
      box.innerHTML = `<div class="m-label">${label}</div><div class="m-value">${(best[k]*100).toFixed(1)}%</div>`;
      metricsGrid.appendChild(box);
    });

    const cm = meta.confusion_matrix; // [[TN, FP],[FN, TP]]
    const conf = document.getElementById('confusionMatrix');
    conf.innerHTML = `
      <div class="conf-cell true"><div class="c-label">True Negative</div><div class="c-value">${cm[0][0]}</div></div>
      <div class="conf-cell false"><div class="c-label">False Positive</div><div class="c-value">${cm[0][1]}</div></div>
      <div class="conf-cell false"><div class="c-label">False Negative</div><div class="c-value">${cm[1][0]}</div></div>
      <div class="conf-cell true"><div class="c-label">True Positive</div><div class="c-value">${cm[1][1]}</div></div>
    `;

    const fi = {};
    meta.feature_importance.forEach(f => { fi[f.feature] = f.importance; });
    renderBars('featureBars', fi);

    modelLoaded = true;
  }catch(e){ console.error(e); }
}

loadOverview();
