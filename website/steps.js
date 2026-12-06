const steps = [...document.querySelectorAll('.timeline-step')];
const image = document.querySelector('#stage-image');
let active = 0;
let ticking = false;

function showStage(index) {
  if (index === active) return;
  active = index;
  steps.forEach((step, i) => step.classList.toggle('active', i === index));
  const col = index % 4, row = Math.floor(index / 4);
  image.style.backgroundPosition = `${col * 100 / 3}% ${row * 50}%`;
  image.setAttribute('aria-label', steps[index].querySelector('h2').textContent + ' visual output');
  document.querySelector('#stage-counter').textContent = `${String(index + 1).padStart(2, '0')} / 12`;
  document.querySelector('#stage-phase').textContent = steps[index].querySelector('.step-num').textContent.split(' / ')[1];
  document.querySelector('#stage-title').textContent = steps[index].querySelector('h2').textContent;
  document.querySelector('#progress-fill').style.width = `${(index + 1) / steps.length * 100}%`;
}

function updateStage() {
  ticking = false;
  const target = window.innerHeight * (window.innerWidth < 850 ? .67 : .5);
  let best = 0, distance = Infinity;
  for (let i = 0; i < steps.length; i++) {
    const rect = steps[i].getBoundingClientRect();
    const d = Math.abs((rect.top + rect.bottom) / 2 - target);
    if (d < distance) { distance = d; best = i; }
  }
  showStage(best);
}

window.addEventListener('scroll', () => {
  if (!ticking) { ticking = true; requestAnimationFrame(updateStage); }
}, { passive: true });
window.addEventListener('resize', updateStage);
updateStage();
