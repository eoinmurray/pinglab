// Explanatory drawings, with elapsed time reconstructed on every seek.
const drawInhibition = (() => {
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

  function excitation(ctx,p){
    const {text,line,dot,signedCell}=tools(ctx);
    const t=p*6;
    line(656,22,656,479);
    const inputs=[{y:115,at:1.15},{y:217,at:2.4},{y:319,at:3.85}];
    for(const inhibited of [false,true]){
      ctx.save();
      ctx.translate(inhibited?680:0,0);
      text(inhibited?'Excitation and inhibition':'Excitation alone',314,36,26);
      const x=376,y=217,r=76;
      const events=inhibited?[...inputs,{y:421,at:3.16,negative:true}]:inputs;
      let voltage=0;
      for(const event of events){
        const age=t-event.at;
        const color=event.negative?blue:red;
        const dx=x-108,dy=y-event.y;
        const length=Math.hypot(dx,dy);
        const u=x-r*dx/length,v=y-r*dy/length;
        line(108,event.y,u,v,color,2.6);
        signedCell(108,event.y,24,!event.negative,age>=-.85 && age<-.66);
        if(age>=-.85 && age<0){
          const f=1+age/.85;
          dot(108+(u-108)*f,event.y+(v-event.y)*f,8,color,paper);
        }
        if(age>=0) voltage+=(event.negative?-.46:.46)*Math.exp(-age/5);
      }
      const fired=!inhibited && t>=3.85;
      const full=fired && t<4.35;
      const level=fired?(full?1:0):clamp(voltage);
      line(x+r,y,603,y,ink,2.5);
      for(const sign of [-1,1]) line(589,y+sign*9,603,y,ink,2.5);
      dot(x,y,r,paper,full?red:ink,3.8);
      ctx.save();ctx.clip();ctx.fillStyle=muted;
      ctx.fillRect(x-r,y+r-2*r*level,2*r,2*r*level);ctx.restore();
      ctx.stroke();
      if(fired && t<4.84) dot(x+r+151*(t-3.85)/.99,y,10,red);
      if(t>=3.85) text(fired?'Spike':'No spike',535,185,23,fired?red:ink);
      text('Target neuron',x,339,21);
      if(inhibited) text('Inhibitory input',152,475,21,blue);
      ctx.restore();
    }
  }

  return excitation;
})();
