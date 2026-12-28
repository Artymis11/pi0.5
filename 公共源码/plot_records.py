import csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def text(x,y,z,sz=22,color='#a9bbc8',weight='400',anchor='start'):
 return f'<text x="{x}" y="{y}" font-size="{sz}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{z}</text>'
def rect(x,y,w,h,c,r=0):
 return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
def card(title,sub):
 return ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="426" viewBox="0 0 1140 426" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
 rect(0,0,1140,426,'#10191f',18),rect(41,33,6,34,'#5de5c3',3),
 text(66,59,title,31,'#f4f7f9','700'),text(42,101,sub,21)]
def write(parts,target):
 target.write_text('\n'.join(parts+['</svg>'])+'\n',encoding='utf-8',newline='\n')
def loss(sub,path,mark,cap):
 base=ROOT/sub
 rows=list(csv.DictReader((base/path).read_text(encoding='utf-8-sig').splitlines()))
 pts=[(int(r['log_step']),float(r['loss'])) for r in rows]
 n=pts[-1][0]
 parts=card(sub+'   /   训练损失',f'{len(pts)} 个原始日志点  ·  横轴为日志步数  ·  纵轴为 loss（对数刻度）')
 X=lambda a:round(126+955*a/n,1)
 Y=lambda b:round(144+215*math.log10(.05/b)/2,1)
 assert all(.0005<=v<=.05 for _,v in pts)
 for v in [.05,.01,.002,.0005]:
  y=Y(v);parts.extend([rect(125,y,961,1,'#32434d'),text(105,y+6,str(v),19,'#a5bbc7',anchor='end')])
 pathpts=" ".join(f'{X(a)},{Y(b)}'for a,b in pts)
 parts.append(f'<polyline points="{pathpts}" fill="none" stroke="#5de5c3" stroke-width="3.3" stroke-linejoin="round"/>')
 for a in ([0,3000,6000,9000,12000,n] if n>10000 else [0,700,1400,2100,2800,n]):
  parts.append(text(X(a),397,format(a,','),19,'#acbeca',anchor='middle'))
 xx=X(min(mark,n))
 parts.append(f'<path d="M{xx} 146 V362" stroke="#f8cb77" stroke-dasharray="5,6" stroke-width="2"/>')
 parts.append(text(xx-12,158,cap,20,'#f8cb77','600','end'))
 write(parts,base/'training.svg')
def memory():
 base=ROOT/'Memory'/'Transformer-MEM'
 row=next(z for z in json.loads((base/'evidence/repair_ablation.json').read_text('utf-8-sig')) if z['step']==640)
 n=int(row['contexts'])
 parts=card('Memory   /   记忆摘要能写对几次？',f'修复微调 640 步  ·  固定 {n} 个留出上下文  ·  统计四个颜色位全部正确的次数')
 for i,(key,title) in enumerate([('full','完整输入'),('last_frame','重复最后一帧和状态'),('clear_text','清空文字摘要')]):
  y=146+82*i
  count=round(n*row[key]['exact_summary']);col=['#5de5c3','#89a9fa','#edb975'][i]
  parts.extend([text(44,y+26,title,22,'#e4edf4','600'),rect(304,y,610,32,'#263a45',6),rect(304,y,round(count*610/n,2),32,col,6),text(1087,y+26,f'{count} / {n}',25,col,'700','end')])
 parts.append(text(44,396,'这是固定历史下的离线摘要准确性。连续实机在第二组出现过上一组的粉键残留。',20))
 write(parts,base/'summary.svg')
if __name__=='__main__':
 memory()
 loss('多物体泛化','evidence/training.csv',10000,'实拍选用 10,000 步')
 loss('蓝色纸巾','证据/训练损失.csv',3506,'日志止于 3,500  ·  实拍 3,506')
