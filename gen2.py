import sys,torch,soundfile as sf,os,json,gc
from qwen_tts import Qwen3TTSModel
s=int(sys.argv[1]); torch.manual_seed(7+s*31); os.makedirs("out",exist_ok=True)
J=json.load(open("lignes.json",encoding="utf-8"))
RT="Dans ma ville, quand tu mens, une lumière s'éteint dans ta maison. Alors un soir, j'ai surveillé ma mère. « Et toi, maman ? » « Moi, j'ai déjà mangé. » Et une lumière s'est éteinte."
ONLY=("05c","06c")
B=Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base",device_map="cpu",dtype=torch.float32)
for n,ref,rt in (("nar","ref/nar.wav",RT),):
    p=B.create_voice_clone_prompt(ref_audio=ref,ref_text=rt)
    for k,t,z in [(k,J[n][k],z) for k in ONLY for z in range(3)]:
        w,sr=B.generate_voice_clone(text=t,language="French",voice_clone_prompt=p); sf.write(f"out/{k}_{s}{z}.wav",w[0],sr); print(k,len(w[0])/sr,flush=True)
