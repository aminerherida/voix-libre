import sys,torch,soundfile as sf,os
from qwen_tts import Qwen3TTSModel
k=int(sys.argv[1]); torch.manual_seed(100+k)
T="Dans ma ville, quand tu mens, une lumière s'éteint dans ta maison. Alors un soir, j'ai surveillé ma mère. « Et toi, maman ? » « Moi, j'ai déjà mangé. » Et une lumière s'est éteinte."
V=["Native French narrator from Paris, young man of 22, warm slightly husky low voice, storytelling close to the microphone, intimate, natural, dramatic, expressive with real emotion, lively pace.",
"Voix de jeune homme français de 25 ans, accent parisien neutre, timbre grave et chaleureux, conteur captivant, parle près du micro, ton intime et dramatique, émotion sincère, débit vif et naturel.",
"French male film trailer storyteller aged 30, native Parisian accent, deep velvety voice, suspenseful and moving, very expressive intonation, natural conversational rhythm, fairly fast.",
"Voix de garçon français de 17 ans, accent parisien neutre, voix claire et sensible, raconte un souvenir bouleversant, la gorge un peu serrée, naturel, expressif, débit assez rapide.",
"Native French male, 28, soft breathy baritone, tells a secret to a friend late at night, vulnerable, tender, with rising tension, natural pauses, clear articulation.",
"Voix masculine française, 24 ans, accent de France métropolitaine, énergique et mystérieuse, narration virale, articulation nette, émotion forte, variations d'intonation marquées."]
m=Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",device_map="cpu",dtype=torch.float32)
os.makedirs("out",exist_ok=True)
for s in range(2):
    w,sr=m.generate_voice_design(text=T,language="French",instruct=V[k]); sf.write(f"out/v{k}_{s}.wav",w[0],sr)
