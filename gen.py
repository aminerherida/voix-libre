import sys,torch,soundfile as sf,os,json,gc
from qwen_tts import Qwen3TTSModel
s=int(sys.argv[1]); torch.manual_seed(7+s*31); os.makedirs("out",exist_ok=True)
J=json.load(open("lignes.json",encoding="utf-8"))
RT="Dans ma ville, quand tu mens, une lumière s'éteint dans ta maison. Alors un soir, j'ai surveillé ma mère. « Et toi, maman ? » « Moi, j'ai déjà mangé. » Et une lumière s'est éteinte."
D=Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",device_map="cpu",dtype=torch.float32)
I="Voix de femme française de 38 ans, accent parisien neutre, maman douce, fatiguée et très tendre, parle tout bas près du micro, sourire dans la voix, émotion retenue, naturelle."
for k,t in J["mam"].items():
    w,sr=D.generate_voice_design(text=t,language="French",instruct=I); sf.write(f"out/{k}_d{s}.wav",w[0],sr)
T="Ne t'inquiète pas, mon cœur. Moi, j'ai déjà mangé. Mais non, je ne suis pas fatiguée. Allez, mange, ça va refroidir. Je t'aime."
torch.manual_seed(500); w,sr=D.generate_voice_design(text=T,language="French",instruct=I); sf.write("out/refmam.wav",w[0],sr)
del D; gc.collect(); torch.manual_seed(7+s*31)
B=Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base",device_map="cpu",dtype=torch.float32)
for n,ref,rt in (("mam","out/refmam.wav",T),("nar","ref/nar.wav",RT)):
    p=B.create_voice_clone_prompt(ref_audio=ref,ref_text=rt)
    for k,t in J[n].items():
        w,sr=B.generate_voice_clone(text=t,language="French",voice_clone_prompt=p); sf.write(f"out/{k}_{s}.wav",w[0],sr); print(k,len(w[0])/sr,flush=True)
