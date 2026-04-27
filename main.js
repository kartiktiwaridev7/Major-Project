/* ═══════════════════════════════════════════════════════
   NOVACARE HOSPITAL — main.js
   Full interactivity + ML API integration
═══════════════════════════════════════════════════════ */

'use strict';

// ── CONFIG ────────────────────────────────────────────
const API_URL = 'http://127.0.0.1:8000/predict';

// ═══════════════════════════════════════════════════════
// 1. PRELOADER
// ═══════════════════════════════════════════════════════
window.addEventListener('load', () => {
  setTimeout(() => {
    document.getElementById('preloader').classList.add('hidden');
  }, 1800);
});

// ═══════════════════════════════════════════════════════
// 2. CUSTOM CURSOR
// ═══════════════════════════════════════════════════════
const cursorDot  = document.getElementById('cursorDot');
const cursorRing = document.getElementById('cursorRing');

if (window.matchMedia('(hover: hover)').matches) {
  let mx = 0, my = 0, rx = 0, ry = 0;
  document.addEventListener('mousemove', e => { mx = e.clientX; my = e.clientY; });
  const animateCursor = () => {
    cursorDot.style.left  = mx + 'px';
    cursorDot.style.top   = my + 'px';
    rx += (mx - rx) * 0.12;
    ry += (my - ry) * 0.12;
    cursorRing.style.left = rx + 'px';
    cursorRing.style.top  = ry + 'px';
    requestAnimationFrame(animateCursor);
  };
  animateCursor();
}

// ═══════════════════════════════════════════════════════
// 3. NAVBAR — scroll shadow + active link
// ═══════════════════════════════════════════════════════
const navbar   = document.getElementById('navbar');
const navLinks = document.querySelectorAll('.nav-link');
const sections = document.querySelectorAll('section[id]');

window.addEventListener('scroll', () => {
  navbar.classList.toggle('scrolled', window.scrollY > 20);

  // Active link on scroll
  let current = '';
  sections.forEach(sec => {
    if (window.scrollY >= sec.offsetTop - 120) current = sec.id;
  });
  navLinks.forEach(link => {
    link.classList.toggle('active', link.dataset.section === current);
  });
}, { passive: true });

// ═══════════════════════════════════════════════════════
// 4. HAMBURGER MENU
// ═══════════════════════════════════════════════════════
const hamburger = document.getElementById('hamburger');
const mobileNav = document.getElementById('navLinks');

hamburger.addEventListener('click', () => {
  hamburger.classList.toggle('open');
  mobileNav.classList.toggle('open');
});
mobileNav.querySelectorAll('a').forEach(a => a.addEventListener('click', () => {
  hamburger.classList.remove('open');
  mobileNav.classList.remove('open');
}));

// ═══════════════════════════════════════════════════════
// 5. PARTICLES
// ═══════════════════════════════════════════════════════
function createParticles() {
  const container = document.getElementById('particles');
  if (!container) return;
  for (let i = 0; i < 22; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    const size = Math.random() * 6 + 3;
    p.style.cssText = `
      width:${size}px; height:${size}px;
      left:${Math.random() * 100}%;
      top:${Math.random() * 100}%;
      opacity:${Math.random() * 0.5 + 0.1};
      animation-duration:${Math.random() * 12 + 8}s;
      animation-delay:${Math.random() * 8}s;
    `;
    container.appendChild(p);
  }
}
createParticles();

// ═══════════════════════════════════════════════════════
// 6. COUNTER ANIMATION
// ═══════════════════════════════════════════════════════
function animateCounters() {
  document.querySelectorAll('.counter').forEach(el => {
    const target = parseInt(el.dataset.target);
    const duration = 2000;
    const start = performance.now();
    const update = (now) => {
      const elapsed = now - start;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = Math.floor(eased * target).toLocaleString();
      if (progress < 1) requestAnimationFrame(update);
      else el.textContent = target.toLocaleString();
    };
    requestAnimationFrame(update);
  });
}

// ═══════════════════════════════════════════════════════
// 7. VITAL COUNTER ANIMATION (hero card)
// ═══════════════════════════════════════════════════════
function animateVitals() {
  document.querySelectorAll('.vital-val[data-target]').forEach(el => {
    const target = parseInt(el.dataset.target);
    let current = 0;
    const step = target / 60;
    const timer = setInterval(() => {
      current = Math.min(current + step, target);
      el.textContent = Math.floor(current);
      if (current >= target) clearInterval(timer);
    }, 25);
  });
}

// ═══════════════════════════════════════════════════════
// 8. SCROLL REVEAL (IntersectionObserver)
// ═══════════════════════════════════════════════════════
const revealObserver = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('visible');
      // Trigger counters when stats band is visible
      if (entry.target.classList.contains('stats-band')) animateCounters();
      revealObserver.unobserve(entry.target);
    }
  });
}, { threshold: 0.12, rootMargin: '0px 0px -50px 0px' });

document.querySelectorAll('.scroll-reveal').forEach(el => revealObserver.observe(el));

// Observe stats band separately
const statsBand = document.querySelector('.stats-band');
if (statsBand) revealObserver.observe(statsBand);

// Trigger vitals on load
setTimeout(animateVitals, 2200);

// ═══════════════════════════════════════════════════════
// 9. RANGE SLIDER — Dynamic fill + display
// ═══════════════════════════════════════════════════════
function initSliders() {
  const sliders = document.querySelectorAll('.slider');
  sliders.forEach(slider => {
    const updateSlider = () => {
      const min = +slider.min, max = +slider.max, val = +slider.value;
      const pct = ((val - min) / (max - min)) * 100;
      slider.style.setProperty('--pct', pct + '%');
    };
    slider.addEventListener('input', updateSlider);
    updateSlider();
  });

  // Specific display bindings
  const bindings = {
    age:      { id:'age-v',      transform: v => v },
    thalach:  { id:'thalach-v',  transform: v => v },
    oldpeak:  { id:'oldpeak-v',  transform: v => (v/10).toFixed(1) },
    trestbps: { id:'trestbps-v', transform: v => v },
    chol:     { id:'chol-v',     transform: v => v },
    ca:       { id:'ca-v',       transform: v => v },
  };

  Object.entries(bindings).forEach(([name, { id, transform }]) => {
    const el  = document.getElementById(name);
    const disp = document.getElementById(id);
    if (el && disp) {
      el.addEventListener('input', () => { disp.textContent = transform(el.value); });
    }
  });
}
initSliders();

// ═══════════════════════════════════════════════════════
// 10. FORM PROGRESS BAR
// ═══════════════════════════════════════════════════════
function updateProgress() {
  const form = document.getElementById('heartForm');
  if (!form) return;

  const allInputs = form.querySelectorAll('input[type=range], select');
  // Radio groups count once
  const radioGroups = [...new Set([...form.querySelectorAll('input[type=radio]')].map(r => r.name))];

  const totalFields = allInputs.length + radioGroups.length;
  let filled = allInputs.length; // ranges are always filled
  radioGroups.forEach(name => {
    if (form.querySelector(`input[name="${name}"]:checked`)) filled++;
  });

  const pct = Math.round((filled / totalFields) * 100);
  const bar = document.getElementById('fpBar');
  if (bar) bar.style.width = pct + '%';
}

document.getElementById('heartForm')?.addEventListener('change', updateProgress);
updateProgress();

// ═══════════════════════════════════════════════════════
// 11. GAUGE CANVAS DRAWING
// ═══════════════════════════════════════════════════════
function drawGauge(canvas, pct, color) {
  const ctx = canvas.getContext('2d');
  const cx = canvas.width / 2;
  const cy = canvas.height - 20;
  const r  = 110;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Track
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, 0, false);
  ctx.strokeStyle = '#f1f5ff';
  ctx.lineWidth = 18;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Gradient fill
  const angle = Math.PI * (pct / 100);
  const grad = ctx.createLinearGradient(cx - r, 0, cx + r, 0);
  grad.addColorStop(0,   '#10b981');
  grad.addColorStop(0.5, '#f59e0b');
  grad.addColorStop(1,   '#ef4444');

  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, Math.PI + angle, false);
  ctx.strokeStyle = grad;
  ctx.lineWidth = 18;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Needle
  const needleAngle = Math.PI + angle;
  const nx = cx + (r - 5) * Math.cos(needleAngle);
  const ny = cy + (r - 5) * Math.sin(needleAngle);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(nx, ny);
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Center dot
  ctx.beginPath();
  ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();

  // Labels
  ctx.font = '600 11px Plus Jakarta Sans, sans-serif';
  ctx.fillStyle = '#94a3b8';
  ctx.textAlign = 'left';  ctx.fillText('0%', cx - r - 8, cy + 16);
  ctx.textAlign = 'right'; ctx.fillText('100%', cx + r + 8, cy + 16);
}

// ═══════════════════════════════════════════════════════
// 12. RENDER RESULT
// ═══════════════════════════════════════════════════════
function renderResult(data) {
  const resultBox = document.getElementById('resultBox');
  const heartForm = document.getElementById('heartForm');
  const pct       = data.percentage;

  let emoji = '💚', color = '#10b981';
  if (pct >= 60)       { emoji = '🔴'; color = '#ef4444'; }
  else if (pct >= 30)  { emoji = '🟡'; color = '#f59e0b'; }

  document.getElementById('rbEmoji').textContent  = emoji;
  document.getElementById('rbLabel').textContent  = data.risk_label;
  document.getElementById('rbLabel').style.color  = color;
  document.getElementById('rbPct').textContent    = pct + '%';
  document.getElementById('rbPct').style.color    = color;
  document.getElementById('gaugeVal').textContent = pct + '%';
  document.getElementById('gaugeVal').style.color = color;

  // Show result, hide form
  heartForm.style.display = 'none';
  resultBox.style.display  = 'block';

  // Animate gauge
  const canvas = document.getElementById('gaugeCanvas');
  let current = 0;
  const targetPct = pct;
  const gaugeAnim = setInterval(() => {
    current = Math.min(current + 1.5, targetPct);
    drawGauge(canvas, current, color);
    if (current >= targetPct) clearInterval(gaugeAnim);
  }, 16);

  // Animate bar
  setTimeout(() => {
    document.getElementById('rbBar').style.width = pct + '%';
  }, 200);

  // Risk factors
  const rfContainer = document.getElementById('rfContainer');
  rfContainer.innerHTML = data.risk_factors.length
    ? data.risk_factors.map(f => `<span class="factor-chip">⚠ ${f}</span>`).join('')
    : `<span style="color:#10b981;font-size:0.85rem;font-weight:600">✅ No major risk factors detected</span>`;

  // Advice
  const advContainer = document.getElementById('adviceContainer');
  advContainer.innerHTML = data.advice
    .map(a => `<div class="advice-item">${a}</div>`).join('');

  // Scroll to result
  resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ═══════════════════════════════════════════════════════
// 13. DEMO RISK COMPUTATION (offline fallback)
// ═══════════════════════════════════════════════════════
function computeDemoRisk(p) {
  let score = 0;
  if (p.age > 55)       score += 2;
  if (p.sex === 1)      score += 1;
  if (p.cp === 0)       score += 2;
  if (p.trestbps > 140) score += 1;
  if (p.chol > 240)     score += 1;
  if (p.thalach < 140)  score += 2;
  if (p.exang === 1)    score += 2;
  if (p.oldpeak > 1.5)  score += 2;
  if (p.ca > 0)         score += 2;
  if (p.thal === 3)     score += 2;

  const pct = Math.round((score / 17) * 100);

  let risk_level = 'LOW', risk_label = 'Low Risk', risk_color = '#10b981';
  if (pct >= 60)       { risk_level='HIGH';     risk_label='High Risk';     risk_color='#ef4444'; }
  else if (pct >= 30)  { risk_level='MODERATE'; risk_label='Moderate Risk'; risk_color='#f59e0b'; }

  const risk_factors = [];
  if (p.age > 55)       risk_factors.push('Age above 55');
  if (p.sex === 1)      risk_factors.push('Male sex');
  if (p.cp === 0)       risk_factors.push('Asymptomatic chest pain');
  if (p.trestbps > 140) risk_factors.push('High resting blood pressure');
  if (p.chol > 240)     risk_factors.push('High cholesterol');
  if (p.thalach < 140)  risk_factors.push('Low maximum heart rate');
  if (p.exang === 1)    risk_factors.push('Exercise-induced angina');
  if (p.oldpeak > 1.5)  risk_factors.push('Significant ST depression');
  if (p.ca > 0)         risk_factors.push('Calcium deposits in vessels');
  if (p.thal === 3)     risk_factors.push('Reversible thalassemia defect');

  const advice = [];
  if (p.trestbps > 140) advice.push('Consult a doctor about hypertension management.');
  if (p.chol > 240)     advice.push('Consider dietary changes to lower cholesterol.');
  if (p.thalach < 140)  advice.push('Regular aerobic exercise improves cardiovascular fitness.');
  if (p.exang === 1)    advice.push('Exercise angina requires prompt medical evaluation.');
  if (!advice.length)   advice.push('Maintain a heart-healthy diet and exercise regularly.', 'Schedule regular cardiovascular check-ups with your physician.');

  return { probability: pct/100, percentage: pct, risk_level, risk_label, risk_color, risk_factors, advice };
}

// ═══════════════════════════════════════════════════════
// 14. FORM SUBMIT HANDLER
// ═══════════════════════════════════════════════════════
document.getElementById('heartForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();

  const form      = e.target;
  const submitBtn = document.getElementById('submitBtn');
  const btnText   = document.getElementById('btn-content');
  const btnLoader = document.getElementById('btnLoader');

  // Helper
  const getRadio = name => {
    const el = form.querySelector(`input[name="${name}"]:checked`);
    return el ? parseInt(el.value) : null;
  };

  const payload = {
    age:      parseInt(document.getElementById('age').value),
    sex:      getRadio('sex'),
    cp:       parseInt(document.getElementById('cp').value),
    trestbps: parseInt(document.getElementById('trestbps').value),
    chol:     parseInt(document.getElementById('chol').value),
    fbs:      getRadio('fbs'),
    restecg:  parseInt(document.getElementById('restecg').value),
    thalach:  parseInt(document.getElementById('thalach').value),
    exang:    getRadio('exang'),
    oldpeak:  parseFloat(document.getElementById('oldpeak').value) / 10,
    slope:    parseInt(document.getElementById('slope').value),
    ca:       parseInt(document.getElementById('ca').value),
    thal:     parseInt(document.getElementById('thal').value),
  };

  // Validate
  if (payload.sex === null || payload.fbs === null || payload.exang === null) {
    showToast('Please select all required fields.', 'error');
    return;
  }

  // Show loader
  submitBtn.disabled = true;
  btnText.style.display = 'none';
  btnLoader.style.display = 'flex';

  try {
    const res = await fetch(API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'API error');
    }
    const data = await res.json();
    showToast('Analysis complete!', 'success');
    renderResult(data);

  } catch (err) {
    console.warn('API offline — using demo mode:', err.message);
    showToast('Demo mode: API not running. Showing estimated result.', 'info');
    const demoData = computeDemoRisk(payload);
    renderResult(demoData);

  } finally {
    submitBtn.disabled = false;
    btnText.style.display = 'flex';
    btnLoader.style.display = 'none';
  }
});

// ═══════════════════════════════════════════════════════
// 15. TOAST NOTIFICATION
// ═══════════════════════════════════════════════════════
function showToast(msg, type = 'info') {
  // Remove existing
  document.querySelectorAll('.toast').forEach(t => t.remove());

  const colors = { success: '#10b981', error: '#ef4444', info: '#1a6bff' };
  const icons  = { success: '✓', error: '✕', info: 'ℹ' };

  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.innerHTML = `<span style="font-size:1rem">${icons[type]}</span> ${msg}`;
  toast.style.cssText = `
    position:fixed; bottom:2rem; right:2rem; z-index:9999;
    background:white; border:1.5px solid ${colors[type]};
    border-left:5px solid ${colors[type]};
    color:#0f172a; padding:0.85rem 1.4rem;
    border-radius:12px; font-size:0.87rem; font-weight:500;
    box-shadow:0 8px 32px rgba(0,0,0,0.12);
    display:flex; align-items:center; gap:10px;
    animation: toast-in 0.4s ease;
    max-width:340px;
  `;

  const style = document.createElement('style');
  style.textContent = '@keyframes toast-in{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}';
  document.head.appendChild(style);

  document.body.appendChild(toast);
  setTimeout(() => {
    toast.style.transition = 'opacity 0.4s ease';
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 400);
  }, 3500);
}

// ═══════════════════════════════════════════════════════
// 16. SMOOTH SCROLL for anchor links
// ═══════════════════════════════════════════════════════
document.querySelectorAll('a[href^="#"]').forEach(link => {
  link.addEventListener('click', e => {
    const target = document.querySelector(link.getAttribute('href'));
    if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
});

// ═══════════════════════════════════════════════════════
// 17. SERVICE CARD TILT EFFECT
// ═══════════════════════════════════════════════════════
document.querySelectorAll('.service-card, .doctor-card').forEach(card => {
  card.addEventListener('mousemove', e => {
    const rect = card.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width  - 0.5;
    const y = (e.clientY - rect.top)  / rect.height - 0.5;
    card.style.transform = `translateY(-5px) rotateX(${-y * 6}deg) rotateY(${x * 6}deg)`;
    card.style.transition = 'none';
  });
  card.addEventListener('mouseleave', () => {
    card.style.transform = '';
    card.style.transition = '';
  });
});

console.log('%c❤ NovaCare Hospital — AI Cardiology Platform', 'color:#1a6bff;font-size:14px;font-weight:bold;');
console.log('%cFastAPI backend: uvicorn api:app --reload --port 8000', 'color:#64748b;font-size:12px;');
