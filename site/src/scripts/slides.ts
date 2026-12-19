const deck = document.querySelector<HTMLElement>('.deck');

if (deck) {
  // Plain Markdown (or component-free MDX) uses H2 headings as slide boundaries.
  if (!deck.querySelector('[data-slide]')) {
    const nodes = [...deck.childNodes];
    let section: HTMLElement | undefined;
    for (const node of nodes) {
      if (!section && node.nodeType === Node.TEXT_NODE && !node.textContent?.trim()) continue;
      if (!section || (node instanceof HTMLElement && node.tagName === 'H2')) {
        section = document.createElement('section');
        section.className = 'slide';
        section.dataset.slide = '';
        deck.append(section);
      }
      section.append(node);
    }
  }

  const slides = [...deck.querySelectorAll<HTMLElement>(':scope > [data-slide]')];
  const controls = document.querySelector<HTMLElement>('.deck-controls')!;
  const previous = controls.querySelector<HTMLButtonElement>('[data-previous]')!;
  const next = controls.querySelector<HTMLButtonElement>('[data-next]')!;
  const fullscreen = controls.querySelector<HTMLButtonElement>('[data-fullscreen]')!;
  const counter = controls.querySelector<HTMLOutputElement>('[data-counter]')!;
  const toc = controls.querySelector<HTMLElement>('[data-toc]')!;
  const tocToggle = toc.querySelector<HTMLButtonElement>('[data-toc-toggle]')!;
  const tocPanel = toc.querySelector<HTMLElement>('.deck-toc-panel')!;
  const tocList = toc.querySelector<HTMLOListElement>('[data-toc-list]')!;
  const tocLinks: HTMLAnchorElement[] = [];
  let tocPinned = false;

  function setTocOpen(open: boolean) {
    tocPanel.hidden = !open;
    tocToggle.setAttribute('aria-expanded', String(open));
    if (!open) tocPinned = false;
  }
  const detailsButton = controls.querySelector<HTMLButtonElement>('[data-figure-details]')!;
  const detailsDialog = document.querySelector<HTMLDialogElement>('[data-figure-details-dialog]')!;
  const detailsContent = detailsDialog.querySelector<HTMLElement>('[data-figure-details-content]')!;
  let current = 0;

  slides.forEach((slide, index) => {
    slide.id ||= `slide-${index + 1}`;
    slide.setAttribute('role', 'group');
    slide.setAttribute('aria-roledescription', 'slide');
    const title = slide.querySelector('h1, h2')?.textContent?.trim();
    slide.setAttribute('aria-label', `${index + 1} of ${slides.length}${title ? `: ${title}` : ''}`);
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = `#${encodeURIComponent(slide.id)}`;
    const number = document.createElement('span');
    number.className = 'deck-toc-number';
    number.textContent = String(index + 1).padStart(2, '0');
    const label = document.createElement('span');
    label.className = 'deck-toc-label';
    label.textContent = title || `Slide ${index + 1}`;
    link.append(number, label);
    link.addEventListener('click', event => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      setTocOpen(false);
      show(index, true, true);
    });
    item.append(link);
    tocList.append(item);
    tocLinks.push(link);
  });

  function show(index: number, updateHash = true, focus = false) {
    if (detailsDialog.open) detailsDialog.close();
    current = Math.max(0, Math.min(slides.length - 1, index));
    slides.forEach((slide, i) => {
      slide.classList.toggle('is-active', i === current);
      slide.inert = i !== current;
      slide.tabIndex = -1;
    });
    previous.disabled = current === 0;
    next.disabled = current === slides.length - 1;
    counter.value = `${current + 1} / ${slides.length}`;
    tocLinks.forEach((link, index) => {
      if (index === current) link.setAttribute('aria-current', 'step');
      else link.removeAttribute('aria-current');
    });
    detailsButton.hidden = !slides[current].matches('.slide-layout--figure')
      || !slides[current].querySelector('figcaption')?.textContent?.trim();
    if (updateHash && location.hash !== `#${slides[current].id}`) history.pushState(null, '', `#${slides[current].id}`);
    deck!.scrollTop = 0;
    if (focus) slides[current].focus({ preventScroll: true });
  }

  function fromHash() {
    const hash = location.hash.slice(1);
    let id: string;
    try { id = decodeURIComponent(hash); } catch { return; }
    const target = document.getElementById(id);
    const index = slides.findIndex(slide => slide === target || (target !== null && slide.contains(target)));
    show(index >= 0 ? index : 0, false);
    if (target && target !== slides[current]) target.scrollIntoView({ block: 'nearest' });
  }

  async function toggleFullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      fullscreen.setAttribute('aria-label', 'Fullscreen unavailable');
      fullscreen.title = 'Fullscreen unavailable';
    }
  }

  if (slides.length) {
    document.body.classList.add('deck-ready');
    controls.hidden = false;
    fullscreen.hidden = !document.fullscreenEnabled;
    fromHash();
    toc.addEventListener('pointerenter', event => {
      if (event.pointerType === 'mouse') setTocOpen(true);
    });
    toc.addEventListener('pointerleave', () => {
      if (!tocPinned && !toc.contains(document.activeElement)) setTocOpen(false);
    });
    tocToggle.addEventListener('click', () => {
      tocPinned = !tocPinned;
      setTocOpen(tocPinned);
    });
    tocToggle.addEventListener('keydown', event => {
      if (event.key !== 'ArrowDown') return;
      event.preventDefault();
      setTocOpen(true);
      tocLinks[current]?.focus();
    });
    toc.addEventListener('focusout', event => {
      if (!(event.relatedTarget instanceof Node) || !toc.contains(event.relatedTarget)) setTocOpen(false);
    });
    document.addEventListener('pointerdown', event => {
      if (event.target instanceof Node && !toc.contains(event.target)) setTocOpen(false);
    });
    previous.addEventListener('click', () => show(current - 1));
    next.addEventListener('click', () => show(current + 1));
    fullscreen.addEventListener('click', toggleFullscreen);
    detailsButton.addEventListener('click', () => {
      const caption = slides[current].querySelector('figcaption');
      if (!caption) return;
      const copy = caption.cloneNode(true) as HTMLElement;
      copy.removeAttribute('id');
      copy.querySelectorAll('[id]').forEach(element => element.removeAttribute('id'));
      detailsContent.replaceChildren(copy);
      detailsDialog.showModal();
    });
    window.addEventListener('hashchange', fromHash);
    window.addEventListener('popstate', fromHash);
    document.addEventListener('fullscreenchange', () => {
      const active = Boolean(document.fullscreenElement);
      const label = active ? 'Exit fullscreen' : 'Enter fullscreen';
      fullscreen.setAttribute('aria-label', label);
      fullscreen.title = label;
      fullscreen.setAttribute('aria-pressed', String(active));
    });

    document.addEventListener('keydown', event => {
      if (detailsDialog.open) return;
      if (event.key === 'Escape' && !tocPanel.hidden) {
        event.preventDefault();
        const restoreFocus = toc.contains(document.activeElement);
        setTocOpen(false);
        if (restoreFocus) tocToggle.focus();
        return;
      }
      if (event.target instanceof Node && toc.contains(event.target)) return;
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      const key = event.key.toLowerCase();
      if (event.target instanceof Element && event.target.closest('a, input, textarea, select, [contenteditable], video, audio')) return;
      // Space on a focused button retains the button's native activation.
      if (key === ' ' && event.target instanceof Element && event.target.closest('button')) return;
      if (key === 'f' && document.fullscreenEnabled) { event.preventDefault(); void toggleFullscreen(); return; }
      const index = key === 'home' ? 0 : key === 'end' ? slides.length - 1
        : ['arrowright', 'arrowdown', 'pagedown'].includes(key) || (key === ' ' && !event.shiftKey) ? current + 1
        : ['arrowleft', 'arrowup', 'pageup'].includes(key) || (key === ' ' && event.shiftKey) ? current - 1 : null;
      if (index !== null) { event.preventDefault(); show(index, true, true); }
    });

    let touch: { x: number; y: number } | undefined;
    deck.addEventListener('touchstart', event => {
      if (event.target instanceof Element && event.target.closest('a, button, input, textarea, select, video, audio')) { touch = undefined; return; }
      const point = event.touches[0];
      touch = event.touches.length === 1 ? { x: point.clientX, y: point.clientY } : undefined;
    }, { passive: true });
    deck.addEventListener('touchend', event => {
      const point = event.changedTouches[0];
      if (!touch || !point) return;
      const dx = point.clientX - touch.x;
      const dy = point.clientY - touch.y;
      touch = undefined;
      if (Math.abs(dx) > 70 && Math.abs(dx) > Math.abs(dy) * 2) show(current + (dx < 0 ? 1 : -1));
    }, { passive: true });
  }
}
