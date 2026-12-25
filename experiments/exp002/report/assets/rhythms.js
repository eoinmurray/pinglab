// Explanatory drawings, with elapsed time reconstructed on every seek.
const rhythmScenes = (() => {
  const style=getComputedStyle(document.documentElement);
  const [ink,blue,red,paper,muted,rule]=['ink','blue','red','paper','muted','rule']
    .map(name=>style.getPropertyValue('--'+name).trim());
  const tau=Math.PI*2;
  const clamp=x=>Math.max(0,Math.min(1,x));

  function tools(ctx){
    ctx.clearRect(0,0,ctx.canvas.width/2,ctx.canvas.height/2);
    ctx.lineJoin=ctx.lineCap='round';
    function text(s,x,y,size=22,color=ink,align='center'){
      ctx.font=size+'px "IBM Plex Sans", sans-serif';
      ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(s,x,y);
    }
    function line(x,y,u,v,color=rule,width=1.5){
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
    }
    function dot(x,y,r,color,border,width=2){
      ctx.beginPath();ctx.arc(x,y,r,0,tau);
      ctx.fillStyle=color;ctx.fill();
      if(border){ctx.lineWidth=width;ctx.strokeStyle=border;ctx.stroke()}
    }
    function signedCell(x,y,r,positive,active){
      const color=positive?red:blue, sign=active?paper:color;
      dot(x,y,r,active?color:paper,color,2.7);
      line(x-r*.48,y,x+r*.48,y,sign,2.8);
      if(positive) line(x,y-r*.48,x,y+r*.48,sign,2.8);
    }
    return {text,line,dot,signedCell};
  }

  // Illustrative examples share the same wiring and time scale. Spike totals vary.
  let seed=903;
  const random=()=>(seed=seed*16807%2147483647)/2147483647;
  const rows=36, span=200;
  const scatter=[], regular=[];
  for(let row=0;row<rows;row++){
    // Independent arrivals with a short gap following each spike.
    for(let time=-100;time<span;time+=5-70*Math.log(random())){
      if(time>=0) scatter.push({row,time});
    }
    const offset=6*(random()-.5);
    for(let t=25;t<span;t+=50){
      regular.push({row,time:t+offset+4*(random()-.5)});
    }
  }
  function subset(n,count){
    const pool=Array.from({length:n},(_,i)=>i);
    return Array.from({length:count},()=>pool.splice(Math.floor(random()*pool.length),1)[0]);
  }
  // Gamma is a frequency band. Use the same irregular recruitment rule at
  // two speeds so the final panel is explicitly an example of the third.
  function irregularRhythm(period){
    const events=[];
    for(let centre=period/2;centre<span;centre+=period){
      const size=12+Math.floor(random()*10);
      const width=period*(.24+.16*random());
      for(const row of subset(rows,size)){
        events.push({row,time:centre+width*(random()-.5)});
      }
    }
    return events;
  }
  const panels=[
    [scatter,'Asynchronous irregular','Spikes are scattered','with no shared beat.'],
    [regular,'Synchronous regular','Neurons fire together','on every beat.'],
    [irregularRhythm(50),'Synchronous irregular','20 Hz · 50 ms per beat',''],
    [irregularRhythm(25),'Gamma rhythm','40 Hz · 25 ms per beat','']
  ];

  function grid(cols,n,x,y,dx,dy){
    return Array.from({length:n},(_,i)=>({
      x:x+dx*(i%cols)+24*(random()-.5),
      y:y+dy*Math.floor(i/cols)+24*(random()-.5)
    }));
  }
  const layout=neuronLayout(rows,164,132,133,73,24,7);
  const neurons=layout.cells;
  const connections=[];
  const pairs=new Set();
  neurons.forEach((source,i)=>{
    const nearby=neurons.map((target,j)=>({target,j,d:layout.distance(source,target)}))
      .filter(({j})=>j!==i).sort((a,b)=>a.d-b.d);
    for(const {target,j} of nearby.slice(0,4)){
      const key=Math.min(i,j)*rows+Math.max(i,j);
      if(pairs.has(key)) continue;
      pairs.add(key);
      connections.push({i,point:layout.connect(source,target)});
    }
  });

  function states(ctx,p){
    const {text,line,dot}=tools(ctx);
    const clock=span*p*1.1, now=Math.min(clock,span);
    panels.forEach(([events,title,note,detail],index)=>{
      ctx.save();ctx.translate(index*328,0);
      if(index===2) line(0,8,0,492,rule,2);
      if(index===0){
        ctx.save();ctx.translate(16,300);ctx.rotate(-Math.PI/2);
        text('Neurons',0,0,18,muted);ctx.restore();
      }
      text(title,164,29,23,index===3?blue:ink);
      const X=t=>26+1.38*t;
      const Y=row=>229+row*4.05;
      const ages=Array(rows).fill(Infinity);
      for(const tick of [0,50,100,150,200]){
        line(X(tick),222,X(tick),378,rule,1);
        text(tick,X(tick),399,17,muted);
      }
      line(X(0),378,X(span),378,muted);
      for(const {row,time} of events){
        if(time>now) continue;
        const age=clock-time;
        ages[row]=Math.min(ages[row],age);
        dot(X(time),Y(row),age<4?2.45:1.75,age<4?red:ink);
      }
      if(now<span) line(X(now),222,X(now),378,red,1.4);
      text('Time (ms)',164,421,18,muted);
      text(note,164,461,index>=2?22:20);
      if(index===2){
        const emphasis=clamp((p-.64)/.16);
        text('Different cells join each beat',328,489,20);
        ctx.globalAlpha=.25+.75*emphasis;
        line(47,482,181,482,blue,2);
        line(475,482,609,482,blue,2);
        ctx.globalAlpha=1;
      }
      text(detail,164,487,20);

      ctx.globalAlpha=.35;
      layout.draw(ctx,muted,1.4);
      ctx.globalAlpha=1;
      for(const {point,i} of connections){
        const f=ages[i]/5;
        if(f<1){
          const {x,y}=point(f);
          dot(x,y,2.6,red);
        }
      }
      neurons.forEach(({x,y},i)=>{
        const firing=ages[i]<4;
        dot(x,y,7.6,firing?red:paper,firing?red:blue,1.9);
      });
      ctx.restore();
    });
  }

  // PING schematic. Each cycle recruits different subsets of both populations.
  seed=1205055190; // Keep PING independent of the preceding layouts.
  const excitatory=grid(5,20,47,83,60,67);
  const inhibitory=grid(3,12,616,83,92,67);
  const cycles=Array.from({length:4},(_,i)=>({
    start:i*25, e:subset(excitatory.length,12), i:subset(inhibitory.length,9)
  }));
  // Bow the two sets of projections in opposite directions.
  const paths=[];
  function connect(sources,targets,positive){
    sources.forEach((a,id)=>{
      for(const k of [0,1]){
        const row=(id%4+k)%4;
        const cols=targets.length/4;
        const b=targets[row*cols+((id*3+k+Math.floor(id/4))%cols)];
        const path=new Path2D();
        const cx=355+158*random(),cy=positive?12+98*random():253+84*random();
        path.moveTo(a.x,a.y);
        path.quadraticCurveTo(cx,cy,b.x,b.y);
        const point=f=>[(1-f)**2*a.x+2*f*(1-f)*cx+f*f*b.x,
                        (1-f)**2*a.y+2*f*(1-f)*cy+f*f*b.y];
        paths.push({path,point,id,positive});
      }
    });
  }
  connect(excitatory,inhibitory,true);
  connect(inhibitory,excitatory,false);

  function gammaLoop(ctx,p){
    const {text,line,dot,signedCell}=tools(ctx);
    const now=100*p, cycle=cycles[Math.min(3,Math.floor(now/25))];
    const phase=now-cycle.start;
    const strength=phase<8?0:Math.exp(-(phase-8)/6);
    text('Excitatory neurons',166,32,24,red);
    text('Inhibitory neurons',706,32,24,blue);
    ctx.save();
    for(const {path,positive,id} of paths){
      const active=positive ? phase<5 && cycle.e.includes(id) :
        phase>=5 && phase<8 && cycle.i.includes(id);
      ctx.globalAlpha=active ? .32 : .055;
      ctx.strokeStyle=positive?red:blue;
      ctx.lineWidth=1.55;
      ctx.stroke(path);
    }
    ctx.restore();
    for(const {point,id,positive} of paths){
      const f=positive?phase/5:(phase-5)/3;
      const active=positive?cycle.e:cycle.i;
      if(f>=0 && f<1 && active.includes(id)) dot(...point(f),5.6,positive?red:blue,paper,1.3);
    }
    excitatory.forEach(({x,y},i)=>{
      if(strength>0){
        ctx.save();ctx.globalAlpha=strength*.36;dot(x,y,26,blue);ctx.restore();
      }
      signedCell(x,y,15,true,phase<4 && cycle.e.includes(i));
    });
    inhibitory.forEach(({x,y},i)=>signedCell(x,y,15,false,
      phase>=5 && phase<9 && cycle.i.includes(i)));
    const status=phase<5?'Excitatory neurons fire':phase<8?'Inhibitory neurons fire':
      phase<14?'Inhibition suppresses firing':'Inhibition fades';
    text(status,434,351,25);

    // Keep the spike record secondary to the moving circuit.
    const X=t=>126+t*6.66;
    text('E (+)',105,407,18,red,'right');
    text('I (−)',105,460,18,blue,'right');
    for(let ms=0;ms<=100;ms+=25){
      line(X(ms),370,X(ms),478,rule);
      text(ms,X(ms),501,18,muted);
    }
    line(X(0),437,X(100),437,rule);
    line(X(0),478,X(100),478,muted);
    for(const {start,e,i} of cycles){
      if(start<=now) for(const row of e) dot(X(start),374+row*3.08,1.65,red);
      if(start+5<=now) for(const row of i) dot(X(start+5),442+row*2.9,1.65,blue);
    }
    if(phase>.35) line(X(now),370,X(now),478,ink,1.2);
    line(X(0),516,X(25),516,ink);
    for(const ms of [0,25]) line(X(ms),511,X(ms),521,ink);
    text('25 ms',X(12.5),542,22);
    text('Time (ms)',459,534,19,muted);
    return phase<5?0:phase<14?1:2;
  }
  return {states,gamma:gammaLoop};
})();
