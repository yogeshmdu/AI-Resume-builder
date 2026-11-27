"""Pure-Python served dark-mode ATS Command Center UI (zero Node.js dependencies)."""

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ResumeForge ATS — High-Tech Python LLM Suite</title>
<style>
  :root {
    --bg: #0b1020; --panel: #121933; --panel-2: #182244; --border: #26335e;
    --text: #e6ecff; --muted: #93a4d4; --accent: #6366f1; --cyan: #22d3ee;
    --green: #10b981; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: radial-gradient(circle at top right, #162044, var(--bg) 55%); color: var(--text); }
  header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; padding: 16px 28px; border-bottom: 1px solid var(--border); background: rgba(11,16,32,.85); backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 20; }
  .brand { display: flex; align-items: center; gap: 12px; }
  .badge { background: linear-gradient(135deg, var(--accent), var(--cyan)); color: #081022; font-weight: 800; padding: 6px 10px; border-radius: 8px; font-size: 13px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  select, input, textarea { background: #0d142b; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; font-size: 13px; font-family: inherit; }
  textarea { width: 100%; min-height: 200px; resize: vertical; line-height: 1.45; }
  button { background: linear-gradient(135deg, var(--accent), #4f46e5); color: #fff; border: none; border-radius: 8px; padding: 9px 15px; font-weight: 600; font-size: 13px; cursor: pointer; transition: transform .12s, opacity .12s; }
  button:hover { opacity: .94; transform: translateY(-1px); }
  button.secondary { background: var(--panel-2); border: 1px solid var(--border); color: var(--text); }
  button.cyan { background: linear-gradient(135deg, #0891b2, var(--cyan)); color: #05131f; }
  .tabs { display: flex; gap: 8px; padding: 14px 28px 0; border-bottom: 1px solid var(--border); overflow-x: auto; }
  .tab { background: transparent; color: var(--muted); border: 1px solid transparent; border-bottom: none; border-radius: 10px 10px 0 0; padding: 10px 16px; }
  .tab.active { background: var(--panel); color: var(--cyan); border-color: var(--border); }
  main { max-width: 1360px; margin: 0 auto; padding: 22px 28px 60px; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(0,0,0,.22); }
  .card h3 { margin: 0 0 12px; font-size: 15px; color: #f1f5ff; display: flex; justify-content: space-between; align-items: center; }
  .score-hero { display: flex; flex-wrap: wrap; gap: 24px; align-items: center; }
  .ring { width: 136px; height: 136px; position: relative; display: grid; place-items: center; }
  .ring svg { transform: rotate(-90deg); width: 136px; height: 136px; }
  .ring .val { position: absolute; text-align: center; }
  .ring .num { font-size: 30px; font-weight: 800; }
  .ring .grade { font-size: 12px; color: var(--cyan); font-weight: 700; }
  .dim-row { margin-bottom: 10px; }
  .dim-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; color: var(--muted); }
  .bar { height: 8px; background: #0b1024; border-radius: 99px; overflow: hidden; }
  .bar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--cyan)); border-radius: 99px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .chip.ok { background: rgba(16,185,129,.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,.35); }
  .chip.miss { background: rgba(239,68,68,.15); color: #fca5a5; border: 1px solid rgba(239,68,68,.35); }
  .chip.pref { background: rgba(245,158,11,.15); color: #fcd34d; border: 1px solid rgba(245,158,11,.35); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  pre { background: #0a0f22; border: 1px solid var(--border); border-radius: 10px; padding: 14px; white-space: pre-wrap; font-size: 12.5px; line-height: 1.5; max-height: 440px; overflow: auto; }
  .muted { color: var(--muted); font-size: 12.5px; }
  .row-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
  .status { font-size: 12px; color: var(--cyan); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge">ResumeForge ATS</span>
    <div>
      <div style="font-weight:700;font-size:15px;">Pure-Python ATS & Multi-LLM Career Engine</div>
      <div class="muted">TF-IDF + BM25 + Taxonomy Scoring + Gemini / OpenAI / Claude / Ollama / Offline NLP</div>
    </div>
  </div>
  <div class="controls">
    <select id="providerSelect" title="LLM Provider">
      <option value="auto">Provider: Auto</option>
      <option value="offline">Offline NLP (Zero-Key)</option>
      <option value="gemini">Google Gemini</option>
      <option value="openai">OpenAI / Compatible</option>
      <option value="anthropic">Anthropic Claude</option>
      <option value="ollama">Ollama Local</option>
    </select>
    <input id="modelInput" placeholder="Model override (optional)" style="width:170px;" />
    <input id="apiKeyInput" type="password" placeholder="API Key (optional)" style="width:180px;" />
    <a href="/docs" target="_blank" style="color:var(--cyan);font-size:12.5px;text-decoration:none;margin-left:6px;">OpenAPI /docs ↗</a>
  </div>
</header>

<div class="tabs">
  <button class="tab active" onclick="switchTab('analyze', this)">1. ATS Analyzer</button>
  <button class="tab" onclick="switchTab('tailor', this)">2. AI Tailor & Rewriter</button>
  <button class="tab" onclick="switchTab('rank', this)">3. Batch Candidate Ranker</button>
  <button class="tab" onclick="switchTab('builder', this)">4. Resume Builder & Career Kit</button>
  <button class="tab" onclick="switchTab('history', this)">5. History</button>
</div>

<main>
  <!-- TAB 1: ANALYZE -->
  <section id="tab-analyze" class="tab-pane active">
    <div class="grid-2">
      <div class="card">
        <h3><span>Resume Input (.pdf, .docx, .md, .txt)</span>
          <button class="secondary" onclick="loadSample()">Load Sample</button>
        </h3>
        <input type="file" id="resumeFile" accept=".pdf,.docx,.txt,.md" onchange="readResumeFile(this)" style="width:100%;margin-bottom:10px;" />
        <textarea id="resumeText" placeholder="Paste resume text or upload a PDF/DOCX/MD/TXT file above..."></textarea>
      </div>
      <div class="card">
        <h3><span>Target Job Description</span></h3>
        <textarea id="jdText" placeholder="Paste target Job Description here..."></textarea>
        <div class="row-actions">
          <button onclick="runAnalyze()">Run Deep ATS Analysis</button>
          <button class="cyan" onclick="runTailor()">Auto-Tailor Resume</button>
          <button class="secondary" onclick="runCareerKit()">Cover Letter & Interview Prep</button>
          <span id="analyzeStatus" class="status"></span>
        </div>
      </div>
    </div>

    <div id="analyzeResult" style="display:none;">
      <div class="grid-2">
        <div class="card">
          <h3>ATS Match Score & Breakdown</h3>
          <div class="score-hero">
            <div class="ring">
              <svg viewBox="0 0 120 120">
                <circle cx="60" cy="60" r="52" stroke="#1e294f" stroke-width="10" fill="none"/>
                <circle id="scoreArc" cx="60" cy="60" r="52" stroke="#22d3ee" stroke-width="10" fill="none" stroke-linecap="round" stroke-dasharray="326.7" stroke-dashoffset="326.7"/>
              </svg>
              <div class="val">
                <div id="scoreNum" class="num">0</div>
                <div id="scoreGrade" class="grade">GRADE -</div>
              </div>
            </div>
            <div style="flex:1;min-width:220px;">
              <div id="passProb" style="font-weight:700;margin-bottom:6px;"></div>
              <div id="irMetrics" class="muted" style="margin-bottom:10px;"></div>
              <div id="dimensionsBox"></div>
            </div>
          </div>
        </div>
        <div class="card">
          <h3>Skill Coverage & LLM Executive Verdict</h3>
          <div id="llmVerdict" style="margin-bottom:12px;font-size:13px;line-height:1.45;"></div>
          <div class="muted" style="margin-bottom:6px;">Matched Skills</div>
          <div id="matchedChips" class="chips" style="margin-bottom:10px;"></div>
          <div class="muted" style="margin-bottom:6px;">Missing Required Skills</div>
          <div id="missingReqChips" class="chips" style="margin-bottom:10px;"></div>
          <div class="muted" style="margin-bottom:6px;">Missing Preferred Skills</div>
          <div id="missingPrefChips" class="chips"></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Prioritized Recommendations & Formatting Diagnostics</h3>
          <ul id="recList" style="padding-left:18px;font-size:13px;line-height:1.55;"></ul>
        </div>
        <div class="card">
          <h3>Bullet Quality Audit (Action Verbs & Metrics)</h3>
          <div style="max-height:280px;overflow:auto;">
            <table><thead><tr><th>Bullet</th><th>Score</th><th>Feedback</th></tr></thead><tbody id="bulletBody"></tbody></table>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: TAILOR & REWRITER -->
  <section id="tab-tailor" class="tab-pane">
    <div class="card">
      <h3>Single-Bullet STAR Rewriter</h3>
      <input id="singleBulletInput" placeholder="e.g. Responsible for building APIs and helping with database speed" style="width:100%;margin-bottom:10px;" />
      <div class="row-actions">
        <button onclick="rewriteSingleBullet()">Upgrade Bullet with AI/STAR</button>
        <span id="bulletStatus" class="status"></span>
      </div>
      <pre id="singleBulletOut" style="display:none;margin-top:12px;"></pre>
    </div>

    <div class="card">
      <h3><span>Tailored ATS Resume Output</span>
        <span id="tailorDelta" class="chip ok" style="display:none;"></span>
      </h3>
      <div class="row-actions" style="margin-bottom:12px;">
        <button onclick="runTailor()">Generate Tailored Resume from Tab 1 Inputs</button>
        <button class="secondary" onclick="exportDoc('pdf')">Export PDF</button>
        <button class="secondary" onclick="exportDoc('docx')">Export DOCX</button>
        <button class="secondary" onclick="exportDoc('html')">Export HTML</button>
        <button class="secondary" onclick="exportDoc('md')">Export Markdown</button>
      </div>
      <textarea id="tailoredMarkdown" placeholder="Tailored resume markdown will appear here..."></textarea>
    </div>
  </section>

  <!-- TAB 3: BATCH RANK -->
  <section id="tab-rank" class="tab-pane">
    <div class="card">
      <h3>Multi-Resume ATS Candidate Leaderboard</h3>
      <p class="muted">Upload multiple resumes (.pdf, .docx, .md, .txt) to rank them against the Target Job Description in Tab 1.</p>
      <input type="file" id="batchFiles" multiple accept=".pdf,.docx,.txt,.md" style="margin-bottom:10px;" />
      <div class="row-actions">
        <button onclick="runBatchRank()">Rank Uploaded Resumes</button>
        <span id="rankStatus" class="status"></span>
      </div>
      <table style="margin-top:14px;">
        <thead><tr><th>Rank</th><th>Candidate</th><th>Score</th><th>Grade</th><th>Matched</th><th>Missing Req</th><th>Top Strength</th><th>Top Gap</th></tr></thead>
        <tbody id="rankBody"></tbody>
      </table>
    </div>
  </section>

  <!-- TAB 4: BUILDER & CAREER KIT -->
  <section id="tab-builder" class="tab-pane">
    <div class="grid-2">
      <div class="card">
        <h3>AI Resume Builder (From Scratch)</h3>
        <div style="display:grid;gap:8px;">
          <input id="bName" placeholder="Full Name (e.g. Alex Rivera)" />
          <input id="bEmail" placeholder="Email" />
          <input id="bRole" placeholder="Target Role (e.g. Senior Python & LLM Engineer)" />
          <input id="bYears" type="number" step="0.5" placeholder="Years of Experience (e.g. 5)" />
          <input id="bSkills" placeholder="Comma-separated skills (Python, FastAPI, RAG, Docker, PostgreSQL)" />
          <textarea id="bBullets" style="min-height:110px;" placeholder="Key experience bullets (one per line)..."></textarea>
          <div class="row-actions">
            <button onclick="buildResume()">Build ATS-Optimized Resume</button>
            <span id="buildStatus" class="status"></span>
          </div>
        </div>
        <pre id="builtResumeOut" style="display:none;margin-top:12px;"></pre>
      </div>
      <div class="card">
        <h3>Cover Letter & Targeted Interview Prep</h3>
        <div class="row-actions" style="margin-bottom:10px;">
          <button onclick="runCareerKit()">Generate From Tab 1 Resume & JD</button>
          <span id="kitStatus" class="status"></span>
        </div>
        <pre id="careerKitOut">Generated cover letter and interview prep will appear here...</pre>
      </div>
    </div>
  </section>

  <!-- TAB 5: HISTORY -->
  <section id="tab-history" class="tab-pane">
    <div class="card">
      <h3><span>Recent ATS Analyses (SQLite)</span><button class="secondary" onclick="loadHistory()">Refresh</button></h3>
      <table>
        <thead><tr><th>ID</th><th>Candidate</th><th>Role</th><th>Score</th><th>Grade</th><th>Timestamp</th></tr></thead>
        <tbody id="historyBody"></tbody>
      </table>
    </div>
  </section>
</main>

<script>
let uploadedFilePayload = { filename: "resume.txt", base64: "" };

function switchTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
  if (id === 'history') loadHistory();
}

function getLLMParams() {
  return {
    provider: document.getElementById('providerSelect').value,
    model: document.getElementById('modelInput').value.trim(),
    api_key: document.getElementById('apiKeyInput').value.trim(),
  };
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const res = reader.result || "";
      resolve(res.includes(',') ? res.split(',')[1] : res);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function readResumeFile(input) {
  const file = input.files[0];
  if (!file) return;
  uploadedFilePayload.filename = file.name;
  uploadedFilePayload.base64 = await fileToBase64(file);
  if (file.name.endsWith('.txt') || file.name.endsWith('.md')) {
    document.getElementById('resumeText').value = await file.text();
  } else {
    document.getElementById('resumeText').value = `[Binary file ready: ${file.name} (${file.size} bytes) — click Run Deep ATS Analysis]`;
  }
}

async function loadSample() {
  const res = await fetch('/api/v1/sample');
  const data = await res.json();
  uploadedFilePayload = { filename: 'sample_resume.md', base64: '' };
  document.getElementById('resumeText').value = data.resume_text;
  document.getElementById('jdText').value = data.jd_text;
}

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, ch => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
  ));
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const raw = await res.text();
    try {
      const parsed = JSON.parse(raw);
      throw new Error(parsed.detail || raw);
    } catch (err) {
      if (err instanceof SyntaxError) throw new Error(raw);
      throw err;
    }
  }
  return await res.json();
}

function buildResumePayload() {
  const txt = document.getElementById('resumeText').value;
  const isBinaryMarker = txt.startsWith('[Binary file ready:');
  return {
    filename: uploadedFilePayload.filename || 'resume.txt',
    resume_text: isBinaryMarker ? '' : txt,
    resume_base64: isBinaryMarker ? uploadedFilePayload.base64 : '',
    jd_text: document.getElementById('jdText').value,
    ...getLLMParams(),
  };
}

async function runAnalyze() {
  const st = document.getElementById('analyzeStatus');
  st.textContent = 'Analyzing...';
  try {
    const data = await apiPost('/api/v1/analyze', { ...buildResumePayload(), include_llm_insight: true });
    st.textContent = `Done (${data.analysis_id})`;
    renderAnalysis(data);
  } catch (e) { st.textContent = 'Error: ' + e.message; }
}

function renderAnalysis(d) {
  document.getElementById('analyzeResult').style.display = 'block';
  const arc = document.getElementById('scoreArc');
  const circ = 326.7;
  arc.style.strokeDashoffset = circ - (circ * d.overall_score / 100);
  document.getElementById('scoreNum').textContent = Math.round(d.overall_score);
  document.getElementById('scoreGrade').textContent = `GRADE ${d.grade}`;
  document.getElementById('passProb').textContent = d.pass_probability;
  document.getElementById('irMetrics').textContent = `TF-IDF Cosine: ${d.tfidf_cosine_similarity} | BM25: ${d.bm25_relevance_score}/100 | Experience: ${d.parsed_resume.total_experience_years} yrs`;

  document.getElementById('dimensionsBox').innerHTML = d.dimensions.map(dim => `
    <div class="dim-row">
      <div class="dim-head"><span>${esc(dim.name)} (${Math.round(dim.weight*100)}%)</span><span>${esc(dim.score)}/100</span></div>
      <div class="bar"><span style="width:${Math.max(0, Math.min(100, Number(dim.score) || 0))}%"></span></div>
    </div>`).join('');

  const ins = d.llm_insight;
  document.getElementById('llmVerdict').innerHTML = ins
    ? `<strong>[${esc(ins.provider)}/${esc(ins.model)}]</strong> ${esc(ins.executive_verdict)}` : '';

  document.getElementById('matchedChips').innerHTML = d.matched_skills.map(s => `<span class="chip ok">${esc(s)}</span>`).join('') || '<span class="muted">None</span>';
  document.getElementById('missingReqChips').innerHTML = d.missing_required_skills.map(s => `<span class="chip miss">${esc(s)}</span>`).join('') || '<span class="muted">None</span>';
  document.getElementById('missingPrefChips').innerHTML = d.missing_preferred_skills.map(s => `<span class="chip pref">${esc(s)}</span>`).join('') || '<span class="muted">None</span>';

  document.getElementById('recList').innerHTML = d.recommendations.map(r => `<li>${esc(r)}</li>`).join('');
  document.getElementById('bulletBody').innerHTML = d.bullet_audits.map(b => `
    <tr><td>${esc(b.bullet)}</td><td><strong>${esc(b.quality_score)}</strong></td><td class="muted">${esc(b.issues.join(' ') || 'Strong STAR bullet')}</td></tr>
  `).join('');
}

async function runTailor() {
  const st = document.getElementById('analyzeStatus');
  st.textContent = 'Tailoring resume...';
  try {
    const data = await apiPost('/api/v1/tailor', buildResumePayload());
    const sign = data.score_delta >= 0 ? '+' : '';
    st.textContent = `Tailored (${sign}${data.score_delta} pts)`;
    document.getElementById('tailoredMarkdown').value = data.tailored_markdown;
    const badge = document.getElementById('tailorDelta');
    badge.style.display = 'inline-block';
    badge.textContent = `${data.before_ats_score} → ${data.after_ats_score} (${sign}${data.score_delta} pts)`;
    switchTab('tailor', document.querySelectorAll('.tab')[1]);
  } catch (e) { st.textContent = 'Error: ' + e.message; }
}

async function rewriteSingleBullet() {
  const bullet = document.getElementById('singleBulletInput').value.trim();
  if (!bullet) return;
  const st = document.getElementById('bulletStatus');
  st.textContent = 'Rewriting...';
  try {
    const data = await apiPost('/api/v1/rewrite-bullet', {
      bullet, jd_text: document.getElementById('jdText').value, ...getLLMParams()
    });
    st.textContent = `Provider: ${data.provider}`;
    const out = document.getElementById('singleBulletOut');
    out.style.display = 'block';
    out.textContent = `REWRITTEN:\n${data.rewritten}\n\nIMPROVEMENTS:\n- ${data.improvements.join('\n- ')}`;
  } catch (e) { st.textContent = 'Error: ' + e.message; }
}

async function exportDoc(fmt) {
  const tailoredMd = document.getElementById('tailoredMarkdown').value.trim();
  const rawTxt = document.getElementById('resumeText').value.trim();
  const md = tailoredMd || (rawTxt.startsWith('[Binary file ready:') ? '' : rawTxt);
  if (!md) return alert('Generate or paste resume markdown first.');
  const res = await fetch('/api/v1/export', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ markdown: md, format: fmt })
  });
  if (!res.ok) return alert('Export failed: ' + await res.text());
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `tailored_resume.${fmt}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function runBatchRank() {
  const files = document.getElementById('batchFiles').files;
  if (!files.length) return alert('Select 1+ resume files first.');
  const st = document.getElementById('rankStatus');
  st.textContent = 'Ranking...';
  const candidates = [];
  for (const f of files) {
    candidates.push({ filename: f.name, resume_base64: await fileToBase64(f) });
  }
  try {
    const data = await apiPost('/api/v1/rank', { candidates, jd_text: document.getElementById('jdText').value });
    st.textContent = `Ranked ${data.length} candidates`;
    document.getElementById('rankBody').innerHTML = data.map(c => `
      <tr><td>#${esc(c.rank)}</td><td>${esc(c.candidate_name)} <span class="muted">(${esc(c.filename)})</span></td>
      <td><strong>${esc(c.overall_score)}</strong></td><td>${esc(c.grade)}</td><td>${esc(c.matched_skill_count)}</td>
      <td>${esc(c.missing_required_count)}</td><td>${esc(c.top_strength)}</td><td class="muted">${esc(c.top_gap)}</td></tr>
    `).join('');
  } catch (e) { st.textContent = 'Error: ' + e.message; }
}

async function buildResume() {
  const st = document.getElementById('buildStatus');
  st.textContent = 'Building...';
  try {
    const skills = document.getElementById('bSkills').value.split(',').map(s => s.trim()).filter(Boolean);
    const bullets = document.getElementById('bBullets').value.split('\n').map(s => s.trim()).filter(Boolean);
    const payload = {
      full_name: document.getElementById('bName').value.trim() || 'Candidate Name',
      email: document.getElementById('bEmail').value.trim(),
      target_role: document.getElementById('bRole').value.trim() || 'Software Engineer',
      years_experience: parseFloat(document.getElementById('bYears').value || '3') || 0,
      skills,
      experiences: bullets.length ? [{ title: document.getElementById('bRole').value.trim() || 'Engineer', company: 'Recent Company', date_range: '2022 - Present', bullets }] : [],
      target_jd_text: document.getElementById('jdText').value,
      ...getLLMParams()
    };
    const data = await apiPost('/api/v1/build-resume', payload);
    st.textContent = 'Done';
    const out = document.getElementById('builtResumeOut');
    out.style.display = 'block';
    out.textContent = (data.ats_score !== null ? `ATS Score vs Target JD: ${data.ats_score}/100\n\n` : '') + data.markdown;
    document.getElementById('tailoredMarkdown').value = data.markdown;
  } catch (e) { st.textContent = 'Error: ' + e.message; }
}

async function runCareerKit() {
  const st = document.getElementById('kitStatus');
  st.textContent = 'Generating...';
  try {
    const base = buildResumePayload();
    const [cl, ip] = await Promise.all([
      apiPost('/api/v1/cover-letter', { ...base, tone: 'executive' }),
      apiPost('/api/v1/interview-prep', base),
    ]);
    st.textContent = 'Ready';
    const qs = ip.questions.map((q, i) => `${i+1}. [${q.category.toUpperCase()}] ${q.question}\n   Why: ${q.why_asked}\n   Tip: ${q.star_coaching_tip}`).join('\n\n');
    document.getElementById('careerKitOut').textContent = `=== COVER LETTER ===\n${cl.cover_letter_markdown}\n\n=== INTERVIEW PREP ===\n${qs}`;
    switchTab('builder', document.querySelectorAll('.tab')[3]);
  } catch (e) { st.textContent = 'Error: ' + e.message; }
}

async function loadHistory() {
  try {
    const res = await fetch('/api/v1/history');
    if (!res.ok) throw new Error(await res.text());
    const rows = await res.json();
    document.getElementById('historyBody').innerHTML = rows.map(r => `
      <tr><td>${esc(r.analysis_id)}</td><td>${esc(r.candidate_name)}</td><td>${esc(r.job_title)}</td>
      <td><strong>${esc(r.overall_score)}</strong></td><td>${esc(r.grade)}</td><td class="muted">${esc(r.created_at)}</td></tr>
    `).join('') || '<tr><td colspan="6" class="muted">No analyses saved yet.</td></tr>';
  } catch (e) {
    document.getElementById('historyBody').innerHTML = `<tr><td colspan="6" class="muted">Failed to load history: ${esc(e.message)}</td></tr>`;
  }
}
</script>
</body>
</html>
"""
