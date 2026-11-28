import os
import re
import shutil
import asyncio
import tempfile

import openai
from openai import AsyncOpenAI

# --- CONFIGURATION (surchargée par variables d'environnement) ---
# On retire espaces et retours à la ligne : une clé copiée-collée sur deux lignes
# donne un en-tête HTTP invalide ("Illegal header value" -> "Connection error").
API_KEY = "".join(os.getenv("ALBERT_API_KEY", "").split()) or None
BASE_URL = os.getenv("ALBERT_BASE_URL", "https://albert.api.etalab.gouv.fr/v1")

# Durée cible d'un segment audio envoyé à Whisper
CHUNK_SECONDS = int(float(os.getenv("CHUNK_MINUTES", "10")) * 60)
# Fenêtre (± secondes) autour de la coupe théorique dans laquelle on cherche un silence
CUT_SEARCH_WINDOW = min(60, CHUNK_SECONDS // 5)
# Nombre de segments transcrits / de parties résumées en parallèle
TRANSCRIBE_CONCURRENCY = int(os.getenv("TRANSCRIBE_CONCURRENCY", "3"))
SUMMARY_CONCURRENCY = int(os.getenv("SUMMARY_CONCURRENCY", "3"))
# Au-delà de cette taille, la transcription est résumée en plusieurs passes
SUMMARY_MAX_CHARS = int(os.getenv("SUMMARY_MAX_CHARS", "60000"))
# Timeout d'UNE requête API (un segment audio ou un appel LLM), pas du traitement complet
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "300"))

# max_retries : le SDK réessaie (avec backoff) sur timeout, 429 et 5xx
client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=REQUEST_TIMEOUT, max_retries=3)

MODELS = {
    "gemma": "google/gemma-4-31B-it",
    "gpt": "openai/gpt-oss-120b"
}

TRANSCRIPTION_MODEL = "openai/whisper-large-v3"

DEFAULT_SUMMARY_PROMPT = """Tu es un assistant expert en rédaction de comptes rendus de réunions professionnelles.
Ton objectif est de produire une synthèse fidèle et structurée basée sur la transcription fournie.
Règles strictes :
1. N'invente AUCUNE information qui ne figure pas explicitement dans le texte.
2. Pas de métadonnées inventées : Ne crée pas de liste de participants, d'horaires, de lieux ou d'échéances si elles ne sont pas clairement dites.
3. Style : Utilise un ton professionnel, neutre et impersonnel ("Il a été discuté...", "Le point sur..."). Évite le style "minutes" avec des tirets pour chaque phrase.
4. Structure : Organise le compte rendu par thèmes ou sujets abordés, avec des titres Markdown clairs.
5. Contenu : Synthétise les échanges en allant à l'essentiel, tout en conservant les décisions prises et les points de blocage éventuels.
6. Format : Produis uniquement le corps du document en Markdown.

Interdictions :
- Ne commence pas par "Voici le compte rendu".
- Ne fais pas de section "Participants" ou "Ordre du jour" si ce n'est pas dans le texte."""

# Prompt de la passe intermédiaire (transcriptions trop longues pour un seul appel)
PARTIAL_NOTES_PROMPT = """Tu reçois un extrait de la transcription d'une longue réunion.
Rédige des notes détaillées et fidèles de cet extrait, en Markdown, dans l'ordre chronologique.
Conserve tous les sujets abordés, les décisions, les chiffres, les noms cités, les actions à mener et les points de blocage.
N'invente rien, n'ajoute ni introduction ni conclusion : ces notes serviront à rédiger le compte rendu final."""


async def log_message(msg, websocket=None):
    """Envoie un log via print et websocket si disponible"""
    print(msg, flush=True)
    if websocket:
        await websocket.send_text(msg)


# ---------------------------------------------------------------------------
# AUDIO : normalisation + découpage
# ---------------------------------------------------------------------------

async def _run(*cmd):
    """Lance une commande sans bloquer l'event loop. Retourne (stdout, stderr), lève si échec."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await proc.communicate()
    except asyncio.CancelledError:
        proc.kill()
        raise
    out, err = out.decode(errors="replace"), err.decode(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} a échoué (code {proc.returncode}) : {err.strip()[-500:]}")
    return out, err


async def convert_to_mp3(src, dst):
    """Convertit n'importe quel audio/vidéo (webm, mp4, wav...) en MP3 mono 16 kHz 32 kb/s."""
    await _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", src,
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k", dst,
    )


def compute_cut_points(duration, silences, chunk_seconds=None, window=None):
    """
    Calcule les instants de coupe (en secondes).
    Pour chaque coupe théorique (tous les `chunk_seconds`), on prend le milieu du silence
    le plus proche dans la fenêtre ±`window` ; à défaut, on coupe à l'instant théorique.
    """
    chunk_seconds = chunk_seconds or CHUNK_SECONDS
    window = CUT_SEARCH_WINDOW if window is None else window
    mids = [(start + end) / 2 for start, end in silences]
    cuts = []
    target = chunk_seconds
    # On évite un dernier segment minuscule (< 25 % de la durée cible)
    while target < duration - chunk_seconds * 0.25:
        candidates = [m for m in mids if abs(m - target) <= window]
        cut = min(candidates, key=lambda m: abs(m - target)) if candidates else target
        cuts.append(round(cut, 2))
        target = cut + chunk_seconds
    return cuts


async def prepare_audio_chunks(file_path, workdir, websocket=None):
    """
    Convertit l'audio en MP3 mono 16 kHz 32 kb/s (ce que Whisper utilise en interne :
    aucune perte utile, ~14 Mo par heure) puis le découpe en segments d'environ
    CHUNK_SECONDS, de préférence sur des silences. Retourne la liste ordonnée des fichiers.
    """
    full = os.path.join(workdir, "full.mp3")
    # Une seule passe : extraction de la piste audio, compression et détection des silences
    try:
        _, err = await _run(
            "ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", file_path,
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k",
            "-af", "silencedetect=noise=-35dB:d=0.4",
            full,
        )
    except RuntimeError as e:
        print(e, flush=True)  # détail ffmpeg dans les logs serveur uniquement
        raise RuntimeError("Fichier audio illisible ou format non supporté.") from e
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", err)]
    silences = list(zip(starts, ends))

    out, _ = await _run(
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", full
    )
    duration = float(out.strip())
    await log_message(f"🗜️ Audio préparé : {duration / 60:.1f} min.", websocket)

    cuts = compute_cut_points(duration, silences)
    if not cuts:
        return [full]

    # Découpe sans ré-encodage (instantanée)
    pattern = os.path.join(workdir, "chunk_%03d.mp3")
    await _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", full,
        "-f", "segment", "-segment_times", ",".join(str(c) for c in cuts),
        "-c", "copy", "-reset_timestamps", "1", pattern,
    )
    chunks = sorted(
        os.path.join(workdir, f) for f in os.listdir(workdir) if f.startswith("chunk_")
    )
    on_silence = sum(1 for c in cuts if any(abs((s + e) / 2 - c) < 0.01 for s, e in silences))
    await log_message(
        f"✂️ Découpage en {len(chunks)} segments (~{CHUNK_SECONDS // 60} min, "
        f"{on_silence}/{len(cuts)} coupes sur un silence).",
        websocket,
    )
    return chunks


# ---------------------------------------------------------------------------
# TRANSCRIPTION
# ---------------------------------------------------------------------------

async def _gather_or_cancel(coros):
    """Comme asyncio.gather, mais annule les tâches restantes dès la première erreur."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def transcribe_file(path, language="fr", prompt=None):
    """Transcrit UN fichier audio (un seul appel API) et retourne le texte."""
    args = {
        "model": TRANSCRIPTION_MODEL,
        "language": language,
        "response_format": "text",
    }
    if prompt:
        args["prompt"] = prompt
    with open(path, "rb") as audio_file:
        result = await client.audio.transcriptions.create(file=audio_file, **args)
    text = result if isinstance(result, str) else getattr(result, "text", str(result))
    return text.strip()


async def transcribe_audio(file_path, language="fr", websocket=None, whisper_prompt=None):
    """Transcrit l'audio via l'API, segment par segment si le fichier est long."""
    await log_message(f"🎙️ Début de la transcription (Langue: {language})...", websocket)

    prompt = whisper_prompt.strip()[:1000] if whisper_prompt and whisper_prompt.strip() else None
    if prompt:
        await log_message(f"💡 Whisper Prompt utilisé : {prompt[:50]}...", websocket)

    with tempfile.TemporaryDirectory(prefix="boresum_") as workdir:
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            chunks = await prepare_audio_chunks(file_path, workdir, websocket)
        else:
            await log_message("⚠️ ffmpeg introuvable : envoi du fichier tel quel, sans découpage.", websocket)
            chunks = [file_path]

        total = len(chunks)
        semaphore = asyncio.Semaphore(TRANSCRIBE_CONCURRENCY)
        done = 0

        async def transcribe_chunk(index, path):
            nonlocal done
            async with semaphore:
                try:
                    text = await transcribe_file(path, language, prompt)
                except Exception as e:
                    raise RuntimeError(f"Transcription du segment {index + 1}/{total} en échec : {e}") from e
                done += 1
                if total > 1:
                    await log_message(f"🎧 Segment transcrit : {done}/{total}", websocket)
                return text

        texts = await _gather_or_cancel(transcribe_chunk(i, p) for i, p in enumerate(chunks))

    await log_message("✅ Transcription terminée.", websocket)
    return "\n\n".join(t for t in texts if t)


# ---------------------------------------------------------------------------
# RÉSUMÉ
# ---------------------------------------------------------------------------

def split_text(text, max_chars):
    """Découpe un texte en blocs de max_chars au plus, en coupant en fin de phrase."""
    sentences = re.split(r"(?<=[.!?…])\s+|\n+", text)
    parts, current = [], ""
    for sentence in sentences:
        if not sentence:
            continue
        # Phrase à elle seule trop longue (transcription sans ponctuation) : coupe brute
        while len(sentence) > max_chars:
            if current:
                parts.append(current)
                current = ""
            parts.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        parts.append(current)
    return parts


async def chat(model, system, user, max_tokens=4096):
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError(
            f"Le modèle a renvoyé une réponse vide (finish_reason={response.choices[0].finish_reason})."
        )
    return content


async def _summarize_in_parts(text, model, system_instruction, part_chars, websocket):
    """Map-reduce : notes détaillées par partie, puis compte rendu final à partir des notes."""
    parts = split_text(text, part_chars)
    total = len(parts)
    await log_message(f"📚 Transcription longue : prise de notes en {total} parties...", websocket)
    semaphore = asyncio.Semaphore(SUMMARY_CONCURRENCY)
    done = 0

    async def notes_for(index, part):
        nonlocal done
        async with semaphore:
            notes = await chat(
                model, PARTIAL_NOTES_PROMPT,
                f"Extrait {index + 1}/{total} de la transcription :\n\n{part}",
                max_tokens=2048,
            )
            done += 1
            await log_message(f"📝 Notes rédigées : {done}/{total}", websocket)
            return f"## Notes de la partie {index + 1}/{total}\n\n{notes.strip()}"

    notes = await _gather_or_cancel(notes_for(i, p) for i, p in enumerate(parts))
    await log_message("🧩 Rédaction du compte rendu final...", websocket)
    return await chat(
        model, system_instruction,
        "Voici des notes détaillées, dans l'ordre chronologique, prises sur la transcription "
        f"d'une même réunion découpée en {total} parties. Rédige un compte rendu unique et "
        "cohérent de l'ensemble de la réunion (ne structure pas par partie) :\n\n"
        + "\n\n".join(notes),
    )


async def generate_compte_rendu(text, model_key="gemma", custom_prompt=None, websocket=None):
    """Génère le résumé ; en plusieurs passes si la transcription est trop longue."""
    selected_model = MODELS.get(model_key, MODELS["gemma"])
    await log_message(f"🧠 Génération du résumé avec {selected_model}...", websocket)

    system_instruction = custom_prompt if custom_prompt and custom_prompt.strip() else DEFAULT_SUMMARY_PROMPT

    if len(text) <= SUMMARY_MAX_CHARS:
        try:
            return await chat(selected_model, system_instruction, f"Voici le texte à synthétiser :\n\n{text}")
        except openai.APIStatusError as e:
            # 400 / 413 / 422 : requête refusée, typiquement contexte du modèle dépassé
            if e.status_code not in (400, 413, 422):
                raise
            await log_message("↩️ Texte refusé par le modèle en un seul appel, passage au résumé par parties.", websocket)
            part_chars = max(2000, len(text) // 2 + 1)
    else:
        part_chars = SUMMARY_MAX_CHARS // 2
    return await _summarize_in_parts(text, selected_model, system_instruction, part_chars, websocket)
