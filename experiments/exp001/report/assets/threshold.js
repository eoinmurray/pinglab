// The same three inputs, with only their timing changed. Voltage is measured
// from rest (empty) to threshold (full). Times are slowed down for display.
const drawThreshold = (() => {
  const style = getComputedStyle(document.documentElement);
  const [ink, blue, red, paper, muted] = ['ink','blue','red','paper','muted']
    .map(name => style.getPropertyValue('--'+name).trim());
  const decayTime = 1, jump = .46, flight = .72;
  const trials = [
    {start:0, title:'Three inputs spaced apart', arrivals:[.85,2.1,3.35]},
    {start:4.5, title:'Three inputs close together', arrivals:[1.35,1.64,1.93]}
  ];
  const x=525, y=271, radius=91;
  const body=new Path2D();
  body.arc(x,y,radius,0,2*Math.PI);

  function arbor(cx,cy,r,n){
    const path=new Path2D();
    function fork(a,b,angle,length,depth){
      const u=a+length*Math.cos(angle), v=b+length*Math.sin(angle);
      path.moveTo(a,b);
      path.lineTo(u,v);
      if(depth) for(const side of [-1,1]){
        fork(u,v,angle+side*.56,length*.68,depth-1);
      }
    }
    for(let i=0;i<n;i++){
      const a=(i+.5)*2*Math.PI/n;
      fork(cx+r*Math.cos(a),cy+r*Math.sin(a),a,r*.3+9,2);
    }
    return path;
  }
  const branches=arbor(x,y,radius,15);
  const inputs=[108,271,434].map((sy,i)=>{
    const sx=106, angle=(i-1)*.64;
    const ex=x-radius*Math.cos(angle), ey=y+radius*Math.sin(angle);
    const path=new Path2D();
    path.moveTo(sx,sy);
    path.bezierCurveTo(sx+(ex-sx)/3,sy,ex-(ex-sx)/3,ey,ex,ey);
    const point=f=>[sx+(ex-sx)*f,sy+(ey-sy)*f*f*(3-2*f)];
    return {sx,sy,path,point,tree:arbor(sx,sy,19,9)};
  });

  function drawTrial(ctx,trial,elapsed,weight=jump,width=3.5,labelScale=1){
    ctx.save();

    ctx.lineJoin=ctx.lineCap='round';
    function stroke(path,color,width){
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke(path);
    }
    function dot(a,b,r,color){
      ctx.beginPath();ctx.arc(a,b,r,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
    }
    function label(text,a,b,color=ink,size=24){
      ctx.font=size*labelScale+'px "IBM Plex Sans", sans-serif';
      ctx.textAlign='center';ctx.fillStyle=color;ctx.fillText(text,a,b);
    }

    label(trial.title,x,40,ink,28);
    ctx.globalAlpha=.55;
    stroke(branches,blue,2.3);
    for(const input of inputs) stroke(input.tree,blue,2.3);
    ctx.globalAlpha=1;
    stroke(new Path2D('M616 271 H825 M810 261 L825 271 L810 281'),blue,3.5);

    let voltage=0, last=0, firedAt=null;
    inputs.forEach(({sx,sy,path,point},i)=>{
      stroke(path,blue,width);
      dot(sx,sy,19,blue);dot(sx,sy,9,paper);dot(sx,sy,6,blue);
      const arrival=trial.arrivals[i], age=elapsed-arrival;
      if(age>=-flight && age<0) dot(...point(1+age/flight),9,red);
      if(age<0) return;
      voltage=voltage*Math.exp(-(arrival-last)/decayTime)+weight;
      last=arrival;
      if(voltage>=1){
        firedAt=arrival;
        voltage=0;
      }
    });
    voltage*=Math.exp(-(elapsed-last)/decayTime);

    // Hold the firing instant briefly so the full circle is visible before reset.
    const age=firedAt===null ? -1 : elapsed-firedAt;
    const firing=age>=0 && age<.42;
    const level=firing ? 1 : voltage;
    ctx.fillStyle=paper;ctx.fill(body);
    ctx.save();
    ctx.clip(body);
    ctx.fillStyle=muted;
    ctx.fillRect(x-radius,y+radius-2*radius*level,2*radius,2*radius*level);
    ctx.restore();
    stroke(body,blue,4);
    if(age>=0 && age<1.12) dot(x+radius+(825-x-radius)*age/1.12,y,10,red);
    if(firing) stroke(body,red,5);
    if(firedAt!==null) label('One spike',764,232,red);
    else if(elapsed>=trial.arrivals[2]) label('No spike',764,232);
    label('Target neuron',x,493);
    ctx.restore();
  }

  function draw(ctx,p,duration){
    const now=p*duration/1000;
    const trial=now<trials[1].start ? trials[0] : trials[1];
    ctx.clearRect(0,0,868,548);
    drawTrial(ctx,trial,now-trial.start);
  }

  // The comparison changes only the voltage jump and its line-width cue.
  const arrivals=[1.35,2.1,2.85];
  draw.weights=function(ctx,p,duration){
    ctx.clearRect(0,0,1312,500);
    ctx.save();
    ctx.fillStyle=style.getPropertyValue('--rule');
    ctx.fillRect(655,16,2,460);
    for(const strong of [false,true]){
      ctx.save();
      ctx.translate(strong?672:0,49);
      ctx.scale(.74,.74);
      const title=strong?'Strong synapses':'Weak synapses';
      drawTrial(ctx,{title,arrivals},p*duration/1000,strong ? .64 : .19,strong?8:2,1.22);
      ctx.restore();
    }
    ctx.restore();
  };
  return draw;
})();
