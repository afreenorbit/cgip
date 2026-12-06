const root = '../';
const $ = (selector) => document.querySelector(selector);
const fmt = (n, digits = 1) => Number(n).toFixed(digits);
const safe = (value) => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const displaySource = {Beijing_BRT:'Beijing-BRT', ShanghaiTech_B:'ShanghaiTech B', FDST:'FDST', Mall:'Mall'};
const methodNames = {'ours - density (fusion_tuned)':'CrowdQ · tuned','ours - density (fusion_rf)':'CrowdQ · all cues','YOLOv8n (ONNX, cv2.dnn)':'YOLOv8n','Haar face cascade':'Haar face cascade','HOG+SVM pedestrian detector':'HOG + SVM'};
let rows = [], shown = 12;

function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines.shift().split(',');
  return lines.map(line => Object.fromEntries(line.split(',').map((value, i) => [headers[i], value])));
}
function imagePath(row) { return root + row.image; }
function panelPath(row) { return root + 'outputs/showcase/all_images/' + row.image.split('/').pop().replace(/\.jpg$/i,'.jpg'); }
function comparisonViews(row) {
  const models = [
    ['Annotated truth', row.true, 'Head dots'],
    ['CrowdQ · tuned', fmt(row.ours_tuned), 'Density regions'],
    ['CrowdQ · all cues', fmt(row.ours_all_cues), 'Density regions'],
    ['YOLOv8n', row.yolo, 'Person boxes'],
    ['HOG + SVM', row.hog, 'Pedestrian boxes'],
    ['Haar faces', row.haar, 'Face boxes'],
  ];
  return models.map(([name,count,kind],i) => `<article class="comparison-view"><div class="model-frame"><img src="${safe(panelPath(row))}" alt="${safe(name)} output on ${safe(row.image.split('/').pop())}" style="transform:translateX(-${i*100/6}%)" loading="lazy"></div><div class="model-meta"><div><span>${safe(kind)}</span><h4>${safe(name)}</h4></div><strong>${safe(count)}</strong></div></article>`).join('');
}
function renderMethods(data) {
  $('#method-table tbody').innerHTML = [...data.methods].sort((a,b) => a.MAE-b.MAE).map(m => `<tr><td>${safe(methodNames[m.method] || m.method)}</td><td>${fmt(m.MAE,2)}</td><td>${fmt(m.RMSE,2)}</td><td>${m.bias > 0 ? '+' : ''}${fmt(m.bias)}</td><td>${fmt(m.corr,2)}</td><td>${fmt(m.FPS)}</td></tr>`).join('');
  const max = Math.max(...data.by_crowd_size.flatMap(b => [b.ours_MAE,b.yolo_MAE]));
  $('#bucket-chart').innerHTML = data.by_crowd_size.map(b => `<article class="bucket-card"><div class="bucket-head"><strong>${safe(b.bucket)} people</strong><span>${b.n} images</span></div><div class="bar-row"><div class="bar-label"><span>CrowdQ</span><strong>${fmt(b.ours_MAE,2)}</strong></div><div class="bar-track"><div class="bar-fill cyan" style="width:${100*b.ours_MAE/max}%"></div></div></div><div class="bar-row"><div class="bar-label"><span>YOLOv8n</span><strong>${fmt(b.yolo_MAE,2)}</strong></div><div class="bar-track"><div class="bar-fill orange" style="width:${100*b.yolo_MAE/max}%"></div></div></div><p class="bucket-winner">Lower error: ${b.winner === 'ours' ? 'CrowdQ' : 'YOLOv8n'}</p></article>`).join('');
}
function filteredRows() {
  const source = $('#source-filter').value, query = $('#search-filter').value.trim().toLowerCase(), sort = $('#sort-filter').value;
  const list = rows.filter(r => (source === 'all' || r.source === source) && (!query || `${r.image} ${r.source}`.toLowerCase().includes(query)));
  const sorters = {'truth-desc':(a,b)=>Number(b.true)-Number(a.true),'truth-asc':(a,b)=>Number(a.true)-Number(b.true),'error-desc':(a,b)=>Math.abs(Number(b.ours_error))-Math.abs(Number(a.ours_error)),'error-asc':(a,b)=>Math.abs(Number(a.ours_error))-Math.abs(Number(b.ours_error))};
  return list.sort(sorters[sort]);
}
function renderImages() {
  const list = filteredRows();
  $('#result-count').textContent = `${list.length} image${list.length === 1 ? '' : 's'}`;
  $('#image-grid').innerHTML = list.length ? list.slice(0,shown).map((r,i)=>`<button class="image-card" data-index="${i}" type="button" aria-label="Inspect ${safe(r.image.split('/').pop())}"><img src="${safe(imagePath(r))}" alt="Crowd scene from ${safe(displaySource[r.source] || r.source)}" loading="lazy"><div class="image-card-body"><span class="image-card-source">${safe(displaySource[r.source] || r.source)}</span><h3>${safe(r.image.split('/').pop())}</h3><div class="counts"><span>TRUTH<strong>${safe(r.true)}</strong></span><span>CROWDQ<strong>${fmt(r.ours_tuned)}</strong></span><span>YOLO<strong>${safe(r.yolo)}</strong></span></div></div></button>`).join('') : '<p class="empty-state">No images match this filter.</p>';
  $('#load-more').hidden = shown >= list.length;
  document.querySelectorAll('.image-card').forEach(card => card.addEventListener('click',()=>openImage(list[Number(card.dataset.index)])));
}
function openImage(r) {
  $('#dialog-content').innerHTML = `<div class="dialog-body"><p class="kicker">${safe(displaySource[r.source] || r.source)} · HELD-OUT TEST IMAGE</p><h2>${safe(r.image.split('/').pop())}</h2><p class="dialog-intro">One image, six rendered views. Count error against ${safe(r.true)} annotated people: CrowdQ ${Number(r.ours_error)>0?'+':''}${fmt(r.ours_error)}, YOLO ${Number(r.yolo_error)>0?'+':''}${safe(r.yolo_error)}.</p><div class="comparison-grid">${comparisonViews(r)}</div><p>Red dots show the head annotations used as ground truth. Both CrowdQ variants estimate people across regions; YOLO, HOG, and Haar draw detections. Counts come from the saved evaluation CSV.</p><a class="text-link" href="compare.html?image=${encodeURIComponent(r.image.split('/').pop())}">Open this image on the Compare page <span aria-hidden="true">↗</span></a></div>`;
  $('#image-dialog').showModal();
}
async function init() {
  try { const response = await fetch(root+'outputs/comparison/comparison.json'); if (!response.ok) throw new Error(response.status); renderMethods(await response.json()); }
  catch(e) { $('#method-table tbody').innerHTML = '<tr><td colspan="6">Could not load comparison results. Serve the repository root with a local HTTP server.</td></tr>'; $('#bucket-chart').textContent = 'Could not load crowd-size results.'; }
  try { const response = await fetch(root+'outputs/showcase/per_image.csv'); if (!response.ok) throw new Error(response.status); rows = parseCSV(await response.text()); renderImages(); const featured = rows.find(r=>r.image.endsWith('Mall__seq_000895.jpg')); if (featured) $('#featured-panels').innerHTML = comparisonViews(featured); }
  catch(e) { $('#image-grid').innerHTML = '<p class="empty-state">Could not load image results. Serve the repository root with a local HTTP server.</p>'; $('#load-more').hidden = true; }
}
['source-filter','sort-filter','search-filter'].forEach(id => $('#'+id).addEventListener(id === 'search-filter' ? 'input' : 'change',()=>{shown=12;renderImages();}));
$('#load-more').addEventListener('click',()=>{shown+=12;renderImages();});
$('#dialog-close').addEventListener('click',()=>$('#image-dialog').close());
$('#image-dialog').addEventListener('click',e=>{if(e.target.id==='image-dialog')e.target.close();});
init();
