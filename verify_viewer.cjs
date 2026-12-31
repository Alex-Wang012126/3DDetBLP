// Optional offline consistency check. Pass an experiment directory.
const fs=require('fs'),z=require('zlib')
const html=fs.readFileSync(process.argv[2]+'/inspect.html','utf8')
const src=html.split('<script>')[1].split('</script>')[0]
new Function(src)
const data=JSON.parse(src.split('const data=')[1].split(';')[0])
let count=0
const totals = data.stats.map(()=>[0,0])
for(const ref of data.frames){
 let f=ref
 if(data.lazy){
  const input=fs.readFileSync(process.argv[2]+'/viewer_frames/'+ref.id+'.js','utf8')
  f=JSON.parse(input.slice('document.currentScript.frame='.length,-1))
  if(f.id!==ref.id||f.rows.length!==ref.rows.length)throw Error(ref.id)
 }
 for(const [i,key] of (data.branches||['plain','rows']).entries()){
  if(f[key].length!==f.rows.length)throw Error(key)
  f[key].forEach((r,j)=>{
   if(r.id!==f.rows[j].id||r.label!==f.rows[j].label||r.score!==f.rows[j].score)throw Error(r.id)
   r.match.forEach((v,t)=>totals[i][t]+=Number(v))
  })
 }
 const bytes=z.inflateSync(Buffer.from(f.depth,'base64'))
 const depth=new Uint16Array(bytes.buffer,bytes.byteOffset,f.w*f.h)
 for(let j=0;j<f.rows.length;j++){
  let r=f.rows[j],m=new Uint8Array(f.w*f.h)
  const runs=new Uint32Array(Uint8Array.from(Buffer.from(f.runs[j],'base64')).buffer)
  for(let i=0;i<runs.length;i+=2)m.fill(1,runs[i],runs[i+1])
  let [x,y,a,b]=r.xyxy,n=0,p=0
  for(let v=Math.floor(y);v<b;v++)for(let u=Math.floor(x);u<a;u++)
   if(depth[v*f.w+u]){p++;n+=m[v*f.w+u]}
  const record=f.sam[j]
  const raw=m.reduce((sum,x)=>sum+x,0)
  const disk=require('path').join(process.argv[2],record.path)
  if(raw!==record.pixels||record.inside>raw||record.inside<n||!fs.existsSync(disk))throw Error('SAM export '+r.id)
  if(n!==r.points||p!==f.plain[j].points)throw Error(r.id)
  count++
 }
}
totals.forEach((t,i)=>t.forEach((v,j)=>{if(v!==Number(data.stats[i][j].tp))throw Error('TP mismatch')}))
console.log(data.frames.length,'frames',count,'validated',totals)
