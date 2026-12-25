// One repeating schedule drives propagation, the local voltage trace and release.
// Times are slowed down for illustration. The trace is an idealised waveform.
const drawSpike = (() => {
  const style = getComputedStyle(document.documentElement);
  const [ink, blue, red, paper, muted, rule] = ['ink','blue','red','paper','muted','rule']
    .map(name => style.getPropertyValue('--'+name).trim());
  const tau = 2*Math.PI;
  const period = 8, launches = [0, 1.15, 3.36, 4.94, 5.94];
  const start = 164, end = 920, probe = 450, y = 122;
  const speed = 440;
  const delay = (probe-start)/speed;

  // Keep the same branching silhouette throughout playback and while seeking.
  let seed = 193;
  const random = () => (seed = seed*16807%2147483647)/2147483647;
  function arbor(x, direction){
    const path = new Path2D();
    function grow(a,b,angle,length,depth){
      const u=a+length*Math.cos(angle), v=b+length*Math.sin(angle);
      path.moveTo(a,b);
      path.quadraticCurveTo((a+u)/2+random()*14-7,(b+v)/2+random()*14-7,u,v);
      if(depth) for(const side of [-1,1]){
        grow(u,v,angle+side*(.2+.65*random()),length*(.6+.24*random()),depth-1);
      }
    }
    for(let i=0;i<9;i++) grow(x,y,direction+.57+i*.64,31+random()*8,3);
    return path;
  }
  const left=arbor(start,0), right=arbor(1148,Math.PI);
  const input=new Path2D('M1148 122 Q1090 138 1046 117 T956 122 M1008 108 Q995 80 966 78 M995 91 L991 68 M1038 114 Q1012 162 979 163 M1005 154 L988 182');
  const terminal=new Path2D('M894 122 C909 122 911 103 922 105 Q930 122 922 139 C911 141 909 122 894 122Z');

  // Relative voltage excursion from rest, including the recovery below rest.
  function pulse(age){
    if(age<-.12 || age>.43) return 0;
    const rise = Math.exp(-((age/(age < 0 ? .042 : .069))**2));
    return rise - .16*Math.exp(-(((age-.184)/.092)**2));
  }

  return function draw(ctx,p){
    const now = p*period;
    ctx.clearRect(0,0,1312,500);
    ctx.save();
    ctx.lineJoin=ctx.lineCap='round';
    function line(x1,y1,x2,y2,color,width=2){
      ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
    }
    function dot(x,y,r,color){
      ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.fillStyle=color;ctx.fill();
    }
    function label(text,x,y,color=ink,size=22,align='center'){
      ctx.font=size+'px "IBM Plex Sans", sans-serif';
      ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(text,x,y);
    }
    ctx.lineWidth=2.3;ctx.strokeStyle=blue;ctx.globalAlpha=.68;
    ctx.stroke(left);ctx.stroke(right);ctx.stroke(input);
    ctx.globalAlpha=1;
    line(start,y,end,y,blue,3.8);
    ctx.fillStyle=blue;ctx.fill(terminal);
    line(956,111,956,133,blue,5);
    for(const x of [start,1148]){
      dot(x,y,18,blue);dot(x,y,9,paper);dot(x,y,6,blue);
    }
    label('Axon',633,69,blue);
    line(570,83,696,83,blue);
    line(686,77,696,83,blue);line(686,89,696,83,blue);
    label('Chemical synapse',936,36);
    line(940,49,940,93,muted,1.4);
    label('Sending neuron',start,250);
    label('Receiving neuron',1148,250);
    line(probe,y+10,probe,203,muted,1.5);
    dot(probe,y,10,ink);dot(probe,y,7,paper);
    label('Recording point',probe,232);
    for(const launch of launches){
      const age=(now-launch+period)%period;
      const x=start+age*speed;
      if(x<=end){
        line(Math.max(start,x-32),y,x,y,red,4);
        dot(x,y,8,red);
      }
      const release=(age-(end-start)/speed)/.59;
      if(release>=0 && release<1){
        // The electrical pulse ends at the terminal. Separate dots cross the gap.
        for(let i=0;i<6;i++){
          const f=release*1.35-i*.065;
          if(f>=0 && f<=1) dot(928+24*f,y+(i%3-1)*9+Math.sin(f*tau+i)*2,2.7,blue);
        }
      }
    }

    // A scrolling window of recent samples. The right edge is the present.
    const x0=182,x1=1220,rest=425,windowSeconds=6;
    line(x0,rest,x1,rest,rule,1.5);
    line(x0,294,x0,456,muted,1.5);
    line(x0,456,x1,456,muted,1.5);
    label('Membrane',x0-18,367,ink,21,'right');
    label('voltage',x0-18,393,ink,21,'right');
    label('Time',700,488,ink,21);
    label('Voltage now',x1,488,muted,20);
    label('Schematic',x0-18,421,muted,18,'right');
    const trace=new Path2D();
    let voltageY;
    for(let x=x0;x<=x1;x++){
      const time=now-(x1-x)*windowSeconds/(x1-x0);
      let excursion=0;
      for(const launch of launches){
        const age=(time-launch-delay+period*2+1)%period-1;
        excursion+=pulse(age);
      }
      voltageY=rest-119*excursion;
      trace.lineTo(x,voltageY);
    }
    ctx.strokeStyle=red;ctx.lineWidth=3.5;ctx.stroke(trace);
    dot(x1,voltageY,5,red);
    for(const launch of launches){
      const age=now-launch-delay;
      if(age<-.006 || age>.38) continue;
      ctx.globalAlpha=Math.min(1,(.38-age)/.23);
      ctx.lineWidth=2.5;
      for(const [x,v] of [[probe,y],[x1-Math.max(0,age)*(x1-x0)/windowSeconds,rest-119]]){
        ctx.beginPath();ctx.arc(x,v,16,0,tau);ctx.stroke();
      }
    }
    ctx.restore();
  };
})();
