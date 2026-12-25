// Synthetic, slowed-down example. Reuse one seeded event history for the
// cell fills, travelling pulses and raster so that scrubbing stays consistent.
const drawNetwork = (() => {
  const style = getComputedStyle(document.documentElement);
  const [ink, blue, red, paper, muted, rule] = ['ink','blue','red','paper','muted','rule']
    .map(name => style.getPropertyValue('--'+name).trim());
  const side=7, focus=24, recordFrom=2, flash=.13;
  const duration=Number(document.querySelector('[aria-labelledby="network"]').dataset.duration)/1000;
  let seed=412;
  function random(){
    seed=seed*16807%2147483647;
    return seed/2147483647;
  }
  const layout=neuronLayout(49,213,268,187,185,41,11);
  // Assign nearby positions to neighbouring layers without changing cell IDs.
  const centre=layout.cells[0];
  const positions=layout.cells.slice(1).sort((a,b)=>a.x-b.x);
  positions.splice(focus,0,centre);
  const cells=[];
  for(let col=0;col<side;col++){
    const layer=positions.slice(col*side,(col+1)*side).sort((a,b)=>a.y-b.y);
    if(layer.includes(centre)){
      layer.splice(layer.indexOf(centre),1);
      layer.splice(focus%side,0,centre);
    }
    layer.forEach((cell,row)=>cells.push(Object.assign(cell,{col,row,spikes:[],history:[]})));
  }

  // Independent Poisson input to every neuron, including before the display
  // window. Weak connections carry additional inputs from the previous column.
  const edges=[];
  const leakTime=.5;
  for(const cell of cells){
    const inputs=[];
    for(let t=-5; ;){
      t-=Math.log(random())/3.6;
      if(t>duration) break;
      inputs.push({time:t,weight:.46});
    }
    if(cell.col>0){
      const firstRow=Math.min(side-3,Math.max(0,cell.row-1));
      for(let k=0;k<3;k++){
        const from=cells[(cell.col-1)*side+firstRow+k];
        const delay=.16+.09*random();
        edges.push({from,delay,point:layout.connect(from,cell)});
        for(const spike of from.spikes) inputs.push({time:spike+delay,weight:.09});
      }
    }
    // Exact exponential leak between arrivals. Threshold and reset use
    // the same normalised voltage convention as the single-cell diagram.
    let voltage=0, last=-5;
    for(const {time,weight} of inputs.sort((a,b)=>a.time-b.time)){
      if(time>duration) break;
      voltage=voltage*Math.exp(-(time-last)/leakTime)+weight;
      if(voltage>=1){
        cell.spikes.push(time);
        voltage=0;
      }
      cell.history.push({time,voltage});
      last=time;
    }
  }

  const clamp=x=>Math.min(1,Math.max(0,x));
  const ease=x=>clamp(x)**2*(3-2*clamp(x));
  const target=cells[focus];
  const [first,second]=target.spikes.filter(s=>s>=recordFrom);
  function level(cell,time){
    const event=cell.history.findLast(e=>e.time<=time);
    return event ? event.voltage*Math.exp(-(time-event.time)/leakTime) : 0;
  }
  function flashing(cell,time){
    return cell.spikes.some(s=>s>=recordFrom && time>=s && time-s<flash);
  }

  return function draw(ctx,p,durationMs,still=false){
    const time=p*durationMs/1000;
    const reveal=ease((time-.35)/1.45);
    const labels=ease((time-1.38)/.55);
    const context=.23+.77*ease((time-second-.4)/.85);
    const halo=still?0:1-clamp((time-(time>=second?second:first))/.4);
    const highlight=time>=first && halo>0;
    const network=ease((time-.96)/.84);
    ctx.clearRect(0,0,868,548);
    ctx.save();
    ctx.lineCap=ctx.lineJoin='round';
    function line(x,y,u,v,c,width=1.5){
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);
      ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke();
    }
    function circle(x,y,r,fill,border,width=2){
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
      if(fill){ctx.fillStyle=fill;ctx.fill()}
      if(border){ctx.lineWidth=width;ctx.strokeStyle=border;ctx.stroke()}
    }
    function label(text,x,y,color=ink,size=22,align='center'){
      ctx.fillStyle=color;ctx.font=size+'px "IBM Plex Sans", sans-serif';
      ctx.textAlign=align;ctx.fillText(text,x,y);
    }

    // Grow the surrounding network out from the cell on the previous slide.

    ctx.save();
    ctx.globalAlpha=labels;
    label('49 neurons',213,39,ink,25);
    label('Raster plot',669,39,ink,25);
    const X=t=>499+(t-recordFrom)/(duration-recordFrom)*340;
    const Y=id=>87+id*7.55;
    ctx.fillStyle=ink;ctx.globalAlpha=labels*.10;
    ctx.fillRect(487,Y(focus)-5,364,10);
    ctx.globalAlpha=labels;
    for(const id of [0,12,24,36,48]){
      label(String(id+1),475,Y(id)+6,id===focus?ink:muted,id===focus?22:18,'right');
      if(id!==focus) line(491,Y(id),847,Y(id),rule,1);
    }
    line(491,76,491,461,muted);
    line(491,461,847,461,muted);
    label('Time',669,510);

    if(!still && time>=recordFrom) line(X(time),76,X(time),461,rule);
    cells.forEach(({spikes},id)=>{
      for(const spike of spikes){
        const age=time-spike;
        if(spike<recordFrom || age<0) continue;
        const fresh=age<flash;
        ctx.globalAlpha=labels*(id===focus?1:context);
        if(id===focus && spike<=second && age<.4 && !still){
          ctx.globalAlpha=1-age/.4;
          circle(X(spike),Y(id),7,null,red,2);
          ctx.globalAlpha=1;
        }
        if(still && id===focus && spike===first) circle(X(spike),Y(id),7,paper,ink);
        circle(X(spike),Y(id),fresh?4:id===focus?3.6:2.3,fresh&&!still?red:ink);
      }
    });
    ctx.restore();

    ctx.save();
    ctx.translate(434+(target.x-434)*reveal,271+(target.y-271)*reveal);
    const radius=91-79*reveal;
    ctx.scale(.7+.3*reveal,.7+.3*reveal);
    ctx.translate(-target.x,-target.y);
    ctx.globalAlpha=network*context*.32;
    layout.draw(ctx,muted,1.6);
    ctx.globalAlpha=network*context;
    for(const {from,point,delay} of edges){
      for(const start of from.spikes){
        if(still || start<recordFrom || time<start || time>=start+delay) continue;
        const f=(time-start)/delay;
        const {x,y}=point(f);
        circle(x,y,4,red);
      }
    }
    cells.forEach((cell,id)=>{
      if(id===focus) return;
      const {x,y}=cell;
      const firing=!still && flashing(cell,time);
      circle(x,y,11,paper,blue);
      if(firing) circle(x,y,11,red);
      else {
        const height=22*level(cell,time);
        ctx.save();ctx.clip();ctx.fillStyle=muted;
        ctx.fillRect(x-11,y+11-height,22,height);ctx.restore();
      }
    });
    ctx.restore();

    const x=434+(target.x-434)*reveal, y=271+(target.y-271)*reveal;
    const firing=!still && flashing(target,time);
    ctx.save();
    ctx.globalAlpha=.55*(1-network);
    for(let i=0;i<15;i++){
      const a=(i+.5)*2*Math.PI/15;
      const point=(r,angle)=>[x+radius*r*Math.cos(angle),y+radius*r*Math.sin(angle)];
      line(...point(1,a),...point(1.38,a),blue,2.3);
      for(const sign of [-1,1]) line(...point(1.38,a),...point(1.69,a+sign*.1),blue,2.3);
    }
    ctx.restore();
    circle(x,y,radius+8,paper);
    circle(x,y,radius,paper,blue,4-2*reveal);
    ctx.save();ctx.clip();
    const height=2*radius*(level(target,time)*reveal+.52*(1-reveal));
    ctx.fillStyle=muted;ctx.fillRect(x-radius,y+radius-height,2*radius,height);
    ctx.restore();
    if(firing) circle(x,y,radius,red);
    ctx.globalAlpha=reveal;
    circle(x,y,radius+6,null,ink,2.4);
    if(highlight){
      ctx.globalAlpha=halo;
      circle(x,y,radius+11,null,red,3);
    }
    ctx.globalAlpha=1;
    ctx.globalAlpha=1-ease((time-second-.4)/.85);
    const baseline=y-radius-64+32*reveal;
    ctx.fillStyle=paper;
    ctx.fillRect(x-58,baseline-22,116,28);
    label('Neuron 25',x,baseline,ink,25-3*reveal);
    ctx.restore();
  };
})();
