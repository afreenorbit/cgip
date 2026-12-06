const slides = [...document.querySelectorAll('.slide')];
const dots = document.getElementById('slide-dots');
const count = document.getElementById('rail-count');
const progress = document.getElementById('deck-progress-fill');
const notesButton = document.getElementById('notes-toggle');
const fullButton = document.getElementById('fullscreen-toggle');
let active = 0;
let navigationTarget = null;
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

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
  slides.forEach((slide, i) => slide.classList.toggle('is-current', i === index));
  dotLinks.forEach((dot, i) => {
    dot.classList.toggle('active', i === index);
    if (i === index) dot.setAttribute('aria-current', 'location');
    else dot.removeAttribute('aria-current');
  });
  count.textContent = `${String(index + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
  progress.style.width = `${(index + 1) / slides.length * 100}%`;
}

function indexFromHash() { return slides.findIndex(slide => `#${slide.id}` === location.hash); }
function visibleIndex() {
  const marker = Math.min(window.innerHeight * .42, 340);
  let index = 0;
  slides.forEach((slide, i) => { if (slide.getBoundingClientRect().top <= marker) index = i; });
  return index;
}
function goTo(index, updateHash = true, instant = false) {
  const next = Math.max(0, Math.min(slides.length - 1, index));
  setActive(next);
  const headerHeight = document.querySelector('.site-header').getBoundingClientRect().height;
  const top = window.scrollY + slides[next].getBoundingClientRect().top - headerHeight;
  navigationTarget = Math.round(top);
  window.scrollTo({ top: navigationTarget, behavior: instant || reducedMotion.matches ? 'instant' : 'smooth' });
  if (updateHash) history.replaceState(null, '', `#${slides[next].id}`);
}
dotLinks.forEach((dot, index) => dot.addEventListener('click', event => {
  event.preventDefault();
  goTo(index);
}));
window.addEventListener('hashchange', () => {
  const index = indexFromHash();
  if (index >= 0) goTo(index, false);
});
let scrollFrame = 0;
window.addEventListener('scroll', () => {
  if (scrollFrame) return;
  scrollFrame = requestAnimationFrame(() => {
    scrollFrame = 0;
    if (navigationTarget !== null) {
      if (Math.abs(window.scrollY - navigationTarget) < 12) navigationTarget = null;
      else return;
    }
    setActive(visibleIndex());
  });
}, { passive: true });
window.addEventListener('scrollend', () => { navigationTarget = null; setActive(visibleIndex()); });
window.addEventListener('wheel', () => { navigationTarget = null; }, { passive: true });
window.addEventListener('touchstart', () => { navigationTarget = null; }, { passive: true });
setActive(indexFromHash() >= 0 ? indexFromHash() : visibleIndex());
window.addEventListener('load', () => {
  const index = indexFromHash();
  if (index >= 0) goTo(index, false, true);
}, { once: true });

function move(delta) { goTo(active + delta); }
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
  if (['ArrowRight', 'ArrowDown', 'PageDown'].includes(event.key) || (event.key === ' ' && !event.target.closest?.('button,a'))) {
    event.preventDefault(); move(1); return;
  }
  if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(event.key)) { event.preventDefault(); move(-1); return; }
  if (event.key === 'Home') { event.preventDefault(); goTo(0); return; }
  if (event.key === 'End') { event.preventDefault(); goTo(slides.length - 1); return; }
  if (event.key.toLowerCase() === 'n') toggleNotes();
  if (event.key.toLowerCase() === 'f') toggleFullscreen();
}, true);
