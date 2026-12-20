import sys,glob,numpy as np,subprocess,parselmouth
from faster_whisper import WhisperModel
m=WhisperModel('small',device='cpu',compute_type='int8')
def lis(f,sr): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(sr),'-f','f32le','-'],capture_output=True).stdout,np.float32)
for f in sorted(sum([glob.glob(a,recursive=True) for a in sys.argv[1:]],[])):
    a=lis(f,16000);d=len(a)/16000;s=parselmouth.Sound(a.astype(float),16000);p=s.to_pitch(None,60,450).selected_array['frequency'];p=p[p>0]
    st=12*np.log2(p/np.median(p));h=s.to_harmonicity().values;h=h[h>-100]
    sg,_=m.transcribe(a,language='fr',word_timestamps=True);w=[x for q in sg for x in q.words]
    print(f.replace('\\','/').split('/')[-1],'%.1fs %3.0f mots/min f0 %3.0f ecart %.1f dt hnr %.1f conf %.2f'%(d,60*len(w)/d,np.median(p),st.std(),h.mean(),np.mean([x.probability for x in w])),'|',' '.join(x.word.strip() for x in w))
