const slides = [...document.querySelectorAll('.slide')];
const dots = document.getElementById('slide-dots');
const count = document.getElementById('rail-count');
const progress = document.getElementById('deck-progress-fill');
const notesButton = document.getElementById('notes-toggle');
const fullButton = document.getElementById('fullscreen-toggle');
let active = 0;

slides.forEach((slide, index) => {
  const link = document.createElement('a');
  link.href = `#${slide.id}`;
  link.setAttribute('aria-label', `Slide ${index + 1}: ${slide.querySelector('h1,h2').textContent.trim()}`);
  link.title = `Slide ${index + 1}`;
  dots.append(link);
});
const dotLinks = [...dots.children];

function setActive(index) {
  if (index === active && dotLinks[index]?.classList.contains('active')) return;
  active = index;
  dotLinks.forEach((dot, i) => {
    dot.classList.toggle('active', i === index);
    if (i === index) dot.setAttribute('aria-current', 'location');
    else dot.removeAttribute('aria-current');
  });
  count.textContent = `${String(index + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
  progress.style.width = `${(index + 1) / slides.length * 100}%`;
}

const observer = new IntersectionObserver(entries => {
  const visible = entries.filter(e => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
  if (visible) setActive(slides.indexOf(visible.target));
}, { rootMargin: '-25% 0px -35% 0px', threshold: [0, .1, .25, .5, .75] });
slides.forEach(slide => observer.observe(slide));
setActive(Math.max(0, slides.findIndex(slide => `#${slide.id}` === location.hash)));
dotLinks.forEach((dot, index) => dot.addEventListener('click', () => setActive(index)));
window.addEventListener('hashchange', () => {
  const index = slides.findIndex(slide => `#${slide.id}` === location.hash);
  if (index >= 0) setActive(index);
});

function move(delta) {
  const next = Math.max(0, Math.min(slides.length - 1, active + delta));
  setActive(next);
  slides[next].scrollIntoView({ behavior: 'smooth' });
}
function toggleNotes() {
  const on = document.body.classList.toggle('show-speaker-cues');
  notesButton.setAttribute('aria-pressed', String(on));
}
function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen?.();
}
notesButton.addEventListener('click', toggleNotes);
fullButton.addEventListener('click', toggleFullscreen);
document.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey || /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '')) return;
  if (event.key === 'ArrowRight' || event.key === 'PageDown') { event.preventDefault(); move(1); }
  if (event.key === 'ArrowLeft' || event.key === 'PageUp') { event.preventDefault(); move(-1); }
  if (event.key.toLowerCase() === 'n') toggleNotes();
  if (event.key.toLowerCase() === 'f') toggleFullscreen();
});
