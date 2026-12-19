// Let the browser lay out the article with its reading fonts before first paint.
// The CSS timeout also covers slow or unavailable scripts and fonts.
document.fonts.ready.then(() => document.documentElement.classList.add('article-ready'));

function prepareFigure(hash) {
  if (!hash) return;
  const figure = document.getElementById(hash.slice(1));
  if (!figure?.matches('figure')) return;
  for (const image of figure.querySelectorAll('img[loading="lazy"]')) {
    image.loading = 'eager';
    image.decode().catch(() => {}); // Leave failures to native alt text and links.
  }
}

// Keep native scrolling, fragment history and responsive picture selection.
for (const event of ['pointerover', 'focusin', 'pointerdown']) {
  document.addEventListener(event, e => {
    const link = e.target.closest('a[href^="#"]');
    if (link) prepareFigure(link.hash);
  });
}
window.addEventListener('hashchange', () => prepareFigure(location.hash));
prepareFigure(location.hash);
