"""
Mode direct : pendant l'enregistrement, le navigateur envoie de courts segments audio
(coupés sur les pauses). Chaque segment est transcrit et éventuellement traduit.
Aucun état n'est conservé côté serveur.
"""
import os
import re
import tempfile

import audio2reu

DIRECTIONS = {
    # sens : (langue parlée, libellé source, libellé cible)
    "en-fr": ("en", "l'anglais", "le français"),
    "fr-en": ("fr", "le français", "l'anglais"),
}

TRANSLATION_PROMPT = """Tu es un interprète professionnel. Traduis fidèlement depuis {src} vers {dst} le texte fourni, qui est un extrait de transcription orale d'une réunion (il peut commencer ou finir au milieu d'une phrase).
Réponds uniquement par la traduction, sans commentaire, sans guillemets et sans rien ajouter."""

# Phrases que Whisper invente sur du silence ou du bruit de fond
HALLUCINATIONS = re.compile(
    r"sous-titres? (réalisés?|faits?) (par|para) la communauté d'amara|amara\.org"
    r"|^\W*merci d'avoir regardé (cette|la) vidéo\W*$"
    r"|^\W*(thanks|thank you) for watching\W*$"
    r"|^\W*sous-titrage\b.{0,40}$",
    re.IGNORECASE,
)


async def translate(text, direction, model):
    _, src, dst = DIRECTIONS[direction]
    return (await audio2reu.chat(
        model, TRANSLATION_PROMPT.format(src=src, dst=dst), text, max_tokens=1024
    )).strip()


async def process_segment(src_path, seq, direction=None, language="fr",
                          model_key="gemma", whisper_prompt=None):
    """Transcrit (et traduit) un segment ; retourne le dict renvoyé au navigateur."""
    model = audio2reu.MODELS.get(model_key, audio2reu.MODELS["gemma"])
    if direction not in DIRECTIONS:
        direction = None
    if direction:
        language = DIRECTIONS[direction][0]
    prompt = whisper_prompt.strip()[:1000] if whisper_prompt and whisper_prompt.strip() else None

    with tempfile.TemporaryDirectory(prefix="boresum_live_") as workdir:
        mp3 = os.path.join(workdir, "segment.mp3")
        # Le navigateur enregistre en webm/opus ou mp4 : on convertit pour l'API
        await audio2reu.convert_to_mp3(src_path, mp3)
        text = await audio2reu.transcribe_file(mp3, language, prompt)

    if HALLUCINATIONS.search(text):
        text = ""

    translation = ""
    if text and direction:
        translation = await translate(text, direction, model)

    return {"seq": seq, "text": text, "translation": translation}
