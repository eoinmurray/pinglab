const slides = [...document.querySelectorAll('.slide')];
const controls = document.querySelector('.controls');
const deck = document.querySelector('.deck');
if (controls && deck && slides.length) {
  function indexFromHash() {
    const match = /^#slide-([1-9]\d*)$/.exec(location.hash);
    const number = match ? Number(match[1]) : 1;
    return Number.isSafeInteger(number) ? Math.min(number, slides.length) - 1 : 0;
  }
  let index = indexFromHash();
  const previous = controls.querySelector('[data-previous]');
  const next = controls.querySelector('[data-next]');
  const output = controls.querySelector('output');
  const hint = document.createElement('span');
  hint.className = 'navigation-hint';
  for (const [className, text] of [['hint-full', 'Use arrows to navigate'], ['hint-compact', 'Use arrows']]) {
    const label = document.createElement('span');
    label.className = className;
    label.textContent = text;
    hint.append(label);
  }
  controls.prepend(hint);
  for (const [button, direction, text] of [[previous, '←', 'Previous'], [next, '→', 'Next']]) {
    const arrow = document.createElement('span');
    arrow.className = 'control-arrow';
    arrow.textContent = direction;
    arrow.setAttribute('aria-hidden', 'true');
    const label = document.createElement('span');
    label.className = 'control-label';
    label.textContent = text;
    button.replaceChildren(...(button === previous ? [arrow, label] : [label, arrow]));
    button.title = `${text} slide (${direction} arrow key)`;
  }

  const titleHeading = slides[0].querySelector('h1');
  const titleLines = [...(titleHeading?.querySelectorAll('.title-line') || [])];
  const titleMeasure = document.createElement('canvas').getContext('2d');
  function fitTitle() {
    if (!titleHeading || !titleLines.length || !titleMeasure || slides[0].hidden) return;
    const available = titleHeading.clientWidth - 4;
    if (available <= 0) return;
    const font = getComputedStyle(titleHeading);
    titleMeasure.font = `${font.fontStyle} ${font.fontWeight} 64px ${font.fontFamily}`;
    const width = Math.max(...titleLines.map(line => titleMeasure.measureText(line.textContent).width));
    const size = width > 0 ? Math.min(64, available * 64 / width) : 64;
    titleHeading.style.setProperty('--title-font-size', `${size}px`);
  }
  const titleContents = slides[0].querySelector('[data-title-toc]');
  if (titleContents) {
    titleContents.replaceChildren();
    slides.slice(1).forEach((slide, offset) => {
      const heading = slide.querySelector('h1,h2')?.cloneNode(true);
      heading?.querySelectorAll('br').forEach(br => br.replaceWith(' '));
      const title = heading?.textContent.replace(/\s+/g, ' ').trim() || `Slide ${offset + 2}`;
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = `#slide-${offset + 2}`;
      link.addEventListener('click', event => {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        index = offset + 1;
        show();
        deck.focus({ preventScroll: true });
      });
      const number = document.createElement('span');
      number.className = 'title-toc-number';
      number.textContent = String(offset + 2).padStart(2, '0');
      number.setAttribute('aria-hidden', 'true');
      const label = document.createElement('span');
      label.className = 'title-toc-label';
      label.textContent = title;
      link.append(number, label);
      item.append(link);
      titleContents.append(item);
    });
  }
  function fit() {
    // Reserve at least 56 pixels for navigation and a matching lower band.
    const scale = Math.min(deck.clientWidth / 1440, Math.max(0, deck.clientHeight - 112) / 810);
    document.documentElement.style.setProperty('--deck-scale', String(scale));
    document.documentElement.style.setProperty('--bar-height', `${(deck.clientHeight - 810 * scale) / 2}px`);
    fitTitle();
  }
  function show() {
    // Focus must not remain inside a slide that is about to be hidden.
    const focusedSlide = document.activeElement?.closest('.slide');
    if (focusedSlide && focusedSlide !== slides[index]) deck.focus({ preventScroll: true });
    slides.forEach((slide, i) => {
      slide.hidden = i !== index;
      slide.classList.toggle('is-active', i === index);
    });
    previous.disabled = index === 0;
    next.disabled = index === slides.length - 1;
    output.textContent = `Slide ${index + 1}/${slides.length}`;
    const hash = `#slide-${index + 1}`;
    if (location.hash !== hash) history.replaceState(history.state, '', hash);
    fitTitle();
  }
  previous.addEventListener('click', () => { index = Math.max(0, index - 1); show(); });
  next.addEventListener('click', () => { index = Math.min(slides.length - 1, index + 1); show(); });
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.target.closest('input,textarea,select,[contenteditable]')) return;
    if (event.key === 'ArrowRight') index = Math.min(slides.length - 1, index + 1);
    else if (event.key === 'ArrowLeft') index = Math.max(0, index - 1);
    else return;
    event.preventDefault(); show();
  });
  deck.tabIndex = -1;
  controls.hidden = false;
  new ResizeObserver(fit).observe(deck);
  window.addEventListener('resize', fit);
  document.fonts.ready.then(fitTitle);
  document.fonts.addEventListener('loadingdone', fitTitle);
  window.addEventListener('hashchange', () => {
    index = indexFromHash(); show();
  });
  show(); fit();
}
