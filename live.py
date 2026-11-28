"""
Mode direct : pendant l'enregistrement, le navigateur envoie de courts segments audio
(coupés sur les pauses). Chaque segment est transcrit, éventuellement traduit, et un
compte rendu provisoire est tenu à jour au fil de l'eau.

L'état est gardé en mémoire (un seul réplica) et purgé après SESSION_TTL d'inactivité.
"""
import os
import re
import time
import asyncio
import tempfile
import traceback

import audio2reu

# Volume de nouvelle transcription (en caractères) déclenchant une mise à jour du compte rendu
LIVE_SUMMARY_MIN_CHARS = int(os.getenv("LIVE_SUMMARY_MIN_CHARS", "1200"))
SESSION_TTL = 2 * 3600

DIRECTIONS = {
    # sens : (langue parlée, libellé source, libellé cible)
    "en-fr": ("en", "l'anglais", "le français"),
    "fr-en": ("fr", "le français", "l'anglais"),
}

TRANSLATION_PROMPT = """Tu es un interprète professionnel. Traduis fidèlement depuis {src} vers {dst} le texte fourni, qui est un extrait de transcription orale d'une réunion (il peut commencer ou finir au milieu d'une phrase).
Réponds uniquement par la traduction, sans commentaire, sans guillemets et sans rien ajouter."""

LIVE_SUMMARY_PROMPT = """Tu tiens à jour, en direct, le compte rendu d'une réunion en cours.
On te fournit le compte rendu actuel (s'il existe) et la suite de la transcription.
Renvoie le compte rendu COMPLET mis à jour, en Markdown et en français :
- intègre les nouveaux éléments à la bonne place, conserve ce qui reste valable, corrige ce que la suite contredit ;
- organise par thèmes avec des titres clairs, et fais ressortir les décisions et les actions à mener ;
- reste synthétique : le document doit rester lisible même si la réunion dure longtemps ;
- n'invente rien, n'ajoute ni introduction ni conclusion, pas de liste de participants si elle n'est pas dite."""

# Phrases que Whisper invente sur du silence ou du bruit de fond
HALLUCINATIONS = re.compile(
    r"sous-titres? (réalisés?|faits?) (par|para) la communauté d'amara|amara\.org"
    r"|^\W*merci d'avoir regardé (cette|la) vidéo\W*$"
    r"|^\W*(thanks|thank you) for watching\W*$"
    r"|^\W*sous-titrage\b.{0,40}$",
    re.IGNORECASE,
)


class LiveSession:
    def __init__(self):
        self.segments = {}       # numéro de segment -> texte transcrit
        self.summarized = set()  # segments déjà intégrés au compte rendu
        self.summary = ""
        self.version = 0         # incrémenté à chaque mise à jour du compte rendu
        self.task = None         # mise à jour du compte rendu en cours
        self.last_activity = time.time()

    def pending(self):
        """Segments (dans l'ordre) pas encore intégrés au compte rendu, et leur texte."""
        seqs = [s for s in sorted(self.segments) if s not in self.summarized]
        text = " ".join(self.segments[s] for s in seqs if self.segments[s])
        return seqs, text


sessions = {}


def get_session(client_id):
    limit = time.time() - SESSION_TTL
    for cid in [c for c, s in sessions.items() if s.last_activity < limit]:
        sessions.pop(cid, None)
    session = sessions.setdefault(client_id, LiveSession())
    session.last_activity = time.time()
    return session


def forget(client_id):
    """Oublie les sessions d'une page (identifiants de la forme <client_id>-<n>)."""
    for cid in [c for c in sessions if c == client_id or c.startswith(client_id + "-")]:
        session = sessions.pop(cid)
        if session.task:
            session.task.cancel()


async def translate(text, direction, model):
    _, src, dst = DIRECTIONS[direction]
    return (await audio2reu.chat(
        model, TRANSLATION_PROMPT.format(src=src, dst=dst), text, max_tokens=1024
    )).strip()


async def _update_summary(session, model):
    seqs, new_text = session.pending()
    if not new_text:
        return
    if session.summary:
        user = f"Compte rendu actuel :\n\n{session.summary}\n\n---\n\nSuite de la transcription :\n\n{new_text}"
    else:
        user = f"Début de la transcription :\n\n{new_text}"
    summary = await audio2reu.chat(model, LIVE_SUMMARY_PROMPT, user, max_tokens=3000)
    session.summary = summary.strip()
    session.summarized.update(seqs)
    session.version += 1


async def _update_summary_logged(session, model):
    try:
        await _update_summary(session, model)
    except asyncio.CancelledError:
        raise
    except Exception:
        # Une mise à jour ratée n'est pas grave : les segments restent en attente
        # et seront repris à la prochaine.
        traceback.print_exc()


def schedule_summary(session, model):
    """Lance une mise à jour en tâche de fond s'il y a assez de nouveau texte (une seule à la fois)."""
    if session.task and not session.task.done():
        return
    _, new_text = session.pending()
    if len(new_text) >= LIVE_SUMMARY_MIN_CHARS:
        session.task = asyncio.ensure_future(_update_summary_logged(session, model))


async def flush_summary(client_id, model_key):
    """Force l'intégration de tout ce qui reste (appelé à l'arrêt de l'enregistrement)."""
    session = get_session(client_id)
    model = audio2reu.MODELS.get(model_key, audio2reu.MODELS["gemma"])
    if session.task and not session.task.done():
        await asyncio.wait([session.task])
    await _update_summary(session, model)
    return {"summary": session.summary, "summary_version": session.version}


async def process_segment(client_id, src_path, seq, direction=None, language="fr",
                          model_key="gemma", whisper_prompt=None, want_summary=False,
                          known_version=0):
    """Transcrit (et traduit) un segment ; retourne le dict renvoyé au navigateur."""
    session = get_session(client_id)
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
    session.segments[seq] = text

    translation = ""
    if text and direction:
        translation = await translate(text, direction, model)

    if want_summary:
        schedule_summary(session, model)

    result = {"seq": seq, "text": text, "translation": translation, "summary_version": session.version}
    if want_summary and session.version > known_version:
        result["summary"] = session.summary
    return result
