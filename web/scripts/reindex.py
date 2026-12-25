"""Build a read-only cosine index from timed [startSeconds, text] segment arrays."""
import os,json,base64,hashlib
from urllib.request import urlopen
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from api.ask import TRANSCRIPTS
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
opts=ort.SessionOptions();opts.intra_op_num_threads=5
session=ort.InferenceSession('model/m.onnx',opts)
tok=Tokenizer.from_file('model/t.json')
tok.enable_truncation(max_length=196);tok.enable_padding()
def embed(texts):
 b=tok.encode_batch(texts)
 x={k:np.array([getattr(i,attr) for i in b],dtype=np.int64) for k,attr in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
 h=session.run(None,x)[0];mask=x['attention_mask'][:,:,None]
 z=(h*mask).sum(1)
 return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
if __name__=='__main__':
 rows=json.load(open('db/catalog.txt'));chunks=[]
 ids=set()
 os.makedirs('trans',exist_ok=True)
 for i,(v,title) in enumerate(rows):
  if v in ids:continue
  ids.add(v)
  if not os.path.exists('trans/'+v):
   from urllib.error import HTTPError
   try:
    with urlopen(TRANSCRIPTS+v+'.json',timeout=25) as response:obj=json.load(response)
   except HTTPError as e:
    if e.code==404:continue
    raise
   assert obj['video_id']==v
   Path('trans/'+v).write_text(json.dumps([[int(s['start']),s['text']] for s in obj['segments']]))
  d=json.load(open('trans/'+v))
  for j in range(0,len(d),2):
   seg=d[j:j+2];text=' '.join(x[1] for x in seg)
   chunks.append([i,j,seg[0][0],title[:82]+' '+text])
 chunks.sort(key=lambda c:len(c[3]))
 print(len(chunks),flush=True)
 out=[]
 for j in range(0,len(chunks),16):
  batch=chunks[j:j+16]
  vec=embed([c[3] for c in batch])
  for c,z in zip(batch,vec):
   out.append(c[:3]+[base64.b64encode(np.rint(z/max(abs(z))*127).astype('int8')).decode()])
  if j%320==0:print(j,flush=True)
 if not out:raise RuntimeError('No vectors')
 for f in Path('db').glob('*.json'):f.unlink()
 for i in range(0,len(out),900):
  json.dump(out[i:i+900],open('db/'+str(i//900)+'.json','w'),separators=(',',':'))

 notes=json.load(open('data.json'))[0]
 vectors=[]
 for j in range(0,len(notes),8):
  batch=notes[j:j+8]
  for a,z in zip(batch,embed([a[1]+'. '+a[2]+'. '+a[3] for a in batch])):
   vectors.append([a[1],a[3],a[4],base64.b64encode(np.rint(z/max(abs(z))*127).astype('int8')).decode()])
 json.dump(vectors,open('db/cards.txt','w'))
