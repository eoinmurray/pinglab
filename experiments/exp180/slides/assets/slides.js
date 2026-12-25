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
  for (const [className, text] of [['hint-full', 'Scroll or use arrows'], ['hint-compact', 'Scroll or ← →']]) {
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

  const titleContents = deck.querySelector('[data-title-toc]');
  if (titleContents) {
    titleContents.replaceChildren();
    slides.forEach((slide, position) => {
      if (position === 0 || slide.contains(titleContents)) return;
      const heading = slide.querySelector('h1,h2')?.cloneNode(true);
      heading?.querySelectorAll('br').forEach(br => br.replaceWith(' '));
      const title = heading?.textContent.replace(/\s+/g, ' ').trim() || `Slide ${position + 1}`;
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = `#slide-${position + 1}`;
      link.addEventListener('click', event => {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        goTo(position);
        deck.focus({ preventScroll: true });
      });
      const number = document.createElement('span');
      number.className = 'title-toc-number';
      number.textContent = String(position + 1).padStart(2, '0');
      number.setAttribute('aria-hidden', 'true');
      const label = document.createElement('span');
      label.className = 'title-toc-label';
      label.textContent = title;
      link.append(number, label);
      item.append(link);
      titleContents.append(item);
    });
  }
  // Measure in canvas pixels, independent of the viewport transform.
  const bodySizes = [
    ['.text-content', 24, 28],
    ['[data-reading-columns="1"] .methods-columns', 23, 24],
    ['[data-reading-columns="2"] .methods-columns', 22, 22],
    ['.methods-columns', 19, 24],
    ['.references-columns', 19, 25],
    ['.source-links', 20, 26],
    ['.panel-figure--note .panel-caption', 20, 23],
    ['.panel-captions', 20, 23],
    ['.parameter-table', 17, 20],
    ['.title-toc', 19, 28],
  ];
  function fitText(slide, position) {
    const columns = slide.querySelector('.methods-columns');
    if (columns) {
      const count = getComputedStyle(columns).columnCount;
      if (count === '1' || count === '2') slide.dataset.readingColumns = count;
      else delete slide.dataset.readingColumns;
    }
    const rule = bodySizes.find(([selector]) => slide.querySelector(selector));
    if (!rule || !matchMedia('screen').matches) return;
    const [selector, min, max] = rule;
    const body = slide.querySelector(selector);
    const padding = parseFloat(getComputedStyle(slide).paddingBlockStart);
    const bottom = parseFloat(getComputedStyle(slide).paddingBlockEnd);
    const figure = body.closest('.panel-figure');
    const boxes = [body];
    const equations = [...body.querySelectorAll('.equation')];
    if (figure) boxes.push(figure);
    function fits(size) {
      body.style.setProperty('--body-size', size + 'px');
      // Centred blocks can spill into either margin. Extra CSS columns
      // instead overflow horizontally, even when the height stays fixed.
      return slide.firstElementChild.offsetTop >= padding - 1 &&
        slide.lastElementChild.offsetTop + slide.lastElementChild.offsetHeight <= slide.clientHeight - bottom + 1 &&
        equations.every(eq => eq.scrollWidth <= eq.clientWidth + 1) &&
        boxes.every(box => box.scrollWidth <= box.clientWidth + 1 &&
          box.scrollHeight <= box.clientHeight + 1);
    }
    // Search in half-pixel steps, keeping a little space around prose.
    let low = min, high = max;
    while (low < high) {
      const size = Math.ceil(low + high) / 2;
      if (fits(size)) low = size;
      else high = size - 0.5;
    }
    const inset = low < max && !body.matches('.methods-columns') ? 0.5 : 0;
    const size = Math.max(min, low - inset);
    const fitsSlide = fits(size);
    if (slide.matches('.slide--text,.slide--contents,[data-reading-columns]')) {
      if (!fitsSlide && !slide.hasAttribute('data-overflow')) {
        console.warn('Slide ' + (position + 1) + ' exceeds its reading area. Shorten or split it.');
      }
      slide.toggleAttribute('data-overflow', !fitsSlide);
    }
  }
  // Each frame occupies a viewport. Keep the canvas centred inside it.
  const frames = slides.map(slide => {
    const frame = document.createElement('div');
    frame.className = 'slide-frame';
    slide.replaceWith(frame);
    frame.append(slide);
    slide.hidden = false;
    return frame;
  });
  function fit() {
    if (!matchMedia('screen').matches) return;
    const { width, height } = frames[0].getBoundingClientRect();
    const scale = Math.min(width / 1440, Math.max(0, height - 112) / 810);
    document.documentElement.style.setProperty('--deck-scale', String(scale));
    document.documentElement.style.setProperty('--bar-height', `${(height - 810 * scale) / 2}px`);
    frames[index].scrollIntoView();
  }
  function decodeImages(slide) {
    return [...slide.querySelectorAll('img')].map(image => {
      image.loading = 'eager';
      return image.decode();
    });
  }
  function activate(position) {
    const focusedSlide = document.activeElement?.closest('.slide');
    if (focusedSlide && focusedSlide !== slides[position]) deck.focus({ preventScroll: true });
    slides[index].classList.remove('is-active');
    index = position;
    slides[index].classList.add('is-active');
    previous.disabled = index === 0;
    next.disabled = index === slides.length - 1;
    output.textContent = `Slide ${index + 1}/${slides.length}`;
    const hash = `#slide-${index + 1}`;
    if (location.hash !== hash) history.replaceState(history.state, '', hash);
    const images = Promise.allSettled(decodeImages(slides[index]));
    for (const neighbor of [slides[index - 1], slides[index + 1]]) {
      if (neighbor) Promise.allSettled(decodeImages(neighbor));
    }
    return images;
  }
  function goTo(position) {
    activate(Math.max(0, Math.min(slides.length - 1, position)));
    frames[index].scrollIntoView();
  }
  window.addEventListener('scroll', () => {
    if (!matchMedia('screen').matches) return;
    const { top, height } = frames[0].getBoundingClientRect();
    const position = Math.max(0, Math.min(slides.length - 1, Math.round(-top / height)));
    if (position !== index) activate(position);
  });
  previous.addEventListener('click', () => goTo(index - 1));
  next.addEventListener('click', () => goTo(index + 1));
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.target.closest('input,textarea,select,[contenteditable]')) return;
    if (event.key === 'ArrowRight') goTo(index + 1);
    else if (event.key === 'ArrowLeft') goTo(index - 1);
    else return;
    event.preventDefault();
  });
  deck.tabIndex = -1;
  controls.hidden = false;
  for (const slide of slides) {
    const columns = slide.querySelector('.methods-columns');
    if (columns?.style.width) slide.style.setProperty('--column-width', columns.style.width);
    const image = slide.querySelector('.central-figure > img');
    if (!image) continue;
    function setAspect() {
      const width = image.naturalWidth || Number(image.getAttribute('width'));
      const height = image.naturalHeight || Number(image.getAttribute('height'));
      if (width && height) slide.style.setProperty('--figure-aspect', width / height);
    }
    setAspect();
    image.addEventListener('load', setAspect);
  }
  history.scrollRestoration = 'manual';
  new ResizeObserver(fit).observe(frames[0]);
  window.addEventListener('hashchange', () => goTo(indexFromHash()));
  fit();
  const firstImages = activate(index);
  // Measure once to request the actual fonts, then fit with their final metrics.
  slides.forEach(fitText);
  const fitted = document.fonts.ready.then(() => slides.forEach(fitText));
  function reveal() {
    document.body.classList.add('slides-ready');
  }
  const timeout = setTimeout(reveal, 2000);
  Promise.all([firstImages, fitted]).then(() => {
    clearTimeout(timeout);
    reveal();
  });
}
