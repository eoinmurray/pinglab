(() => {
  const scenes = {brain: drawBrain, spike: drawSpike, threshold: drawThreshold, network: drawNetwork, weights: drawThreshold.weights, task: drawDigits, learning: drawLearning, excitation: drawInhibition};
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  for (const slide of document.querySelectorAll('.slide:has(canvas)')) {
    const scene=slide.getAttribute('aria-labelledby');
    const duration=Number(slide.dataset.duration);
    const still=Number(slide.dataset.still ?? 1);
    const canvas=slide.querySelector('canvas');
    const ctx=canvas.getContext('2d');
    canvas.width=2*Number(canvas.getAttribute("width") || 1312);
    canvas.height=2*Number(canvas.getAttribute("height") || 500);
    ctx.scale(2,2);
    const bar=document.createElement('div');
    bar.className='transport';
    bar.innerHTML='<button>Play</button><input type="range" min="0" max="1000" aria-label="Animation progress"><output aria-live="off"></output><small>Illustration</small>';

    slide.append(bar);
    const [button,range,readout]=bar.children;
    const phases=slide.querySelectorAll('[data-phase]');
    const state={progress:0};
    function paint() {
      range.value=state.progress*1000;
      range.style.setProperty('--played',state.progress*100+'%');
      readout.value=Math.round(state.progress*100)+'%';
      range.setAttribute('aria-valuetext',readout.value);
      const staticView=motion.matches && animation.paused && state.progress===still;
      const phase=scenes[scene](ctx,state.progress,duration,staticView);
      phases.forEach((line,i)=>line.classList.toggle('current',i===phase));
    }
    function action(label) {
      button.textContent=label;
      button.dataset.action=label;
    }
    const animation=anime.animate(state,{
      progress:1,duration,ease:'linear',autoplay:false,loop:true,
      onUpdate:paint,onComplete:()=>action('Replay')
    });
    function play() {
      action('Pause');
      if (animation.completed || state.progress>=1) animation.restart();
      else animation.play();
    }
    function pause() {
      animation.pause();
      action(animation.completed ? 'Replay' : 'Play');
    }
    button.onclick = () => animation.paused ? play() : pause();
    range.oninput = () => {
      pause();
      const fraction=range.valueAsNumber/1000;
      animation.seek(fraction*duration, true);
      state.progress=fraction;
      paint();
      action(range.valueAsNumber === 1000 ? 'Replay' : 'Play');
    };
    function enter() {
      pause();
      if (!slide.classList.contains('is-active')) return;
      const initial=motion.matches ? still : 0;
      animation.seek(duration*initial,true);
      state.progress=initial;
      paint();
      if (!motion.matches) play();
      else action(state.progress>=1 ? "Replay" : "Play");
    }
    new MutationObserver(enter).observe(slide,{attributes:true,attributeFilter:['class']});
    motion.addEventListener('change',enter);
    document.fonts.ready.then(enter);
    window.addEventListener('beforeprint',() => scenes[scene](ctx,still,duration,true));
    window.addEventListener('afterprint',paint);
  }
})();
