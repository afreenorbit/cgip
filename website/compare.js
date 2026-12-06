const sourceSelect = document.querySelector('#compare-source');
const imageSelect = document.querySelector('#compare-image');
const models = [
  {name:'Annotated truth', key:'true', type:'RED HEAD DOTS', icon:'hgi-target-01', detail:'The human annotation: one red dot on each head.'},
  {name:'CrowdQ · tuned', key:'ours_tuned', type:'DENSITY ESTIMATE', icon:'hgi-layers-01', detail:'Our shipped model: coloured regions and estimated people.'},
  {name:'CrowdQ · all cues', key:'ours_all_cues', type:'DENSITY ESTIMATE', icon:'hgi-grid-view', detail:'The same approach with every visual cue enabled.'},
  {name:'YOLOv8n', key:'yolo', type:'PERSON DETECTOR', icon:'hgi-focus-point', detail:'Boxes on people the detector can resolve.'},
  {name:'HOG + SVM', key:'hog', type:'PEDESTRIAN DETECTOR', icon:'hgi-user-group', detail:'Boxes on detected full-body pedestrians.'},
  {name:'Haar faces', key:'haar', type:'FACE DETECTOR', icon:'hgi-eye', detail:'Boxes on detected frontal faces.'},
];
const labels = {Mall:'Mall',FDST:'FDST',Beijing_BRT:'Beijing-BRT',ShanghaiTech_B:'ShanghaiTech B'};
let rows = [];
const esc = value => String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const csv = text => { const [header,...lines]=text.trim().split(/\r?\n/); const keys=header.split(','); return lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[keys[i],v]))); };
const basename = row => row.image.split('/').pop();
const panel = row => `../outputs/showcase/all_images/${basename(row)}`;
const currentList = () => rows.filter(r=>sourceSelect.value==='all'||r.source===sourceSelect.value);

function populateImages(preferred) {
  const list = currentList();
  imageSelect.innerHTML = list.map(r=>`<option value="${esc(basename(r))}">${esc(basename(r))} · ${r.true} people</option>`).join('');
  imageSelect.value = list.some(r=>basename(r)===preferred) ? preferred : basename(list[0]);
  render();
}
function render() {
  const row = rows.find(r=>basename(r)===imageSelect.value);
  if (!row) return;
  const list = currentList(), position = list.findIndex(r=>r===row)+1;
  document.querySelector('#compare-title').textContent = basename(row);
  document.querySelector('#compare-truth').textContent = row.true;
  document.querySelector('#compare-position').textContent = `${labels[row.source]||row.source} · image ${position} of ${list.length}`;
  document.querySelector('#compare-grid').innerHTML = models.map((m,i)=>{
    const value = Number(row[m.key]), truth = Number(row.true), error = value-truth;
    const count = i===0 ? row.true : (i===1||i===2 ? value.toFixed(1) : String(value));
    const errorText = i===0 ? 'Reference count' : `Error: ${error>0?'+':''}${i===1||i===2?error.toFixed(1):error}`;
    return `<article class="compare-card ${i===0?'truth-card':''}"><div class="compare-card-head"><div class="compare-card-heading"><span class="model-icon"><i class="hgi-stroke ${m.icon}" aria-hidden="true"></i></span><div><p>${m.type}</p><h3>${m.name}</h3></div></div><strong>${count}</strong></div><div class="model-frame"><img src="${esc(panel(row))}" alt="${esc(m.name)} output on ${esc(basename(row))}" style="transform:translateX(-${i*100/6}%)"></div><div class="compare-card-foot"><span>${m.detail}</span><b class="${Math.abs(error)<5?'error-good':'error-bad'}">${errorText}</b></div></article>`;
  }).join('');
  const url = new URL(location.href); url.searchParams.set('image',basename(row)); history.replaceState(null,'',url);
}
sourceSelect.addEventListener('change',()=>populateImages());
imageSelect.addEventListener('change',render);
function move(offset) { const list=currentList(); const idx=list.findIndex(r=>basename(r)===imageSelect.value); imageSelect.value=basename(list[(idx+offset+list.length)%list.length]); render(); }
document.querySelector('#previous-image').addEventListener('click',()=>move(-1));
document.querySelector('#next-image').addEventListener('click',()=>move(1));

fetch('../outputs/showcase/per_image.csv').then(r=>{if(!r.ok)throw new Error(r.status);return r.text()}).then(text=>{
  rows=csv(text); const requested=new URL(location.href).searchParams.get('image'); const found=rows.find(r=>basename(r)===requested);
  if(found) sourceSelect.value=found.source;
  populateImages(found&&requested);
}).catch(()=>{document.querySelector('#compare-title').textContent='Could not load comparison data';document.querySelector('#compare-grid').textContent='Serve the repository root with a local HTTP server.';});
