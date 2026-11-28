import os
import shutil
import time
import uuid
import uvicorn
import asyncio
import json
import secrets
import tempfile
import traceback
from fastapi import FastAPI, UploadFile, File, Form, Request, WebSocket, WebSocketDisconnect, BackgroundTasks, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPBasic, HTTPBasicCredentials

import audio2reu
import export
import live

app = FastAPI()
templates = Jinja2Templates(directory="templates")
# Feuille de style commune aux pages (aucune donnée sensible : pas d'authentification)
app.mount("/static", StaticFiles(directory="static"), name="static")
security = HTTPBasic()

# --- AUTHENTIFICATION ---
def check_auth(credentials: HTTPBasicCredentials = Depends(security)):
    """
    Vérifie uniquement le mot de passe via Basic Auth.
    Le login est ignoré (l'utilisateur peut mettre ce qu'il veut ou laisser vide).
    """
    # Mot de passe attendu
    correct_password = os.getenv("APP_PASSWORD", "secret")

    # Comparaison sécurisée uniquement sur le mot de passe
    # (en bytes : compare_digest refuse les str non-ASCII)
    is_correct_password = secrets.compare_digest(
        credentials.password.encode("utf-8"), correct_password.encode("utf-8")
    )

    if not is_correct_password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Mot de passe incorrect",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username

# --- GESTION WEBSOCKET ---
HISTORY_TTL = 2 * 3600  # secondes pendant lesquelles un résultat non récupéré est conservé

class ConnectionManager:
    """
    Garde l'historique des messages de chaque client : si le WebSocket tombe pendant
    un traitement long, le navigateur se reconnecte et reçoit ce qu'il a manqué
    (y compris le résultat final) au lieu de tout perdre.
    """
    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}
        self.history: dict[str, list[str]] = {}
        self.last_activity: dict[str, float] = {}

    async def connect(self, websocket: WebSocket, client_id: str, since: int = 0):
        await websocket.accept()
        self.active_connections[client_id] = websocket
        for message in self.history.get(client_id, [])[since:]:
            await websocket.send_text(message)

    def disconnect(self, client_id: str, websocket: WebSocket = None):
        # Ne pas supprimer une connexion plus récente du même client (reconnexion)
        if websocket is None or self.active_connections.get(client_id) is websocket:
            self.active_connections.pop(client_id, None)

    def forget(self, client_id: str):
        self.history.pop(client_id, None)
        self.last_activity.pop(client_id, None)

    def purge_old(self):
        limit = time.time() - HISTORY_TTL
        for client_id in [c for c, t in self.last_activity.items() if t < limit]:
            self.forget(client_id)

    async def send_log(self, message: str, client_id: str):
        self.history.setdefault(client_id, []).append(message)
        self.last_activity[client_id] = time.time()
        websocket = self.active_connections.get(client_id)
        if websocket:
            try:
                await websocket.send_text(message)
            except Exception:
                # Client déconnecté : le traitement continue, il rattrapera à la reconnexion
                self.disconnect(client_id, websocket)

    async def send_json(self, data: dict, client_id: str):
        await self.send_log(json.dumps(data), client_id)

manager = ConnectionManager()

# --- ROUTES ---

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request, username: str = Depends(check_auth)): # <--- Protection ici
    return templates.TemplateResponse(request, "index.html", {
        "uid": str(uuid.uuid4()),
        "default_prompt": audio2reu.DEFAULT_SUMMARY_PROMPT
    })

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str, since: int = 0):
    # Note: Les WebSockets ne supportent pas headers d'auth facilement.
    # La sécurité repose sur le fait que la page initiale ("/") est protégée
    # et que client_id est un UUID aléatoire non devinable.
    # `since` = nombre de messages déjà reçus par le client (reprise après coupure).
    await manager.connect(websocket, client_id, max(0, since))
    try:
        while True:
            # Le client envoie "done" une fois le résultat affiché : on libère la mémoire
            if await websocket.receive_text() == "done":
                manager.forget(client_id)
    except WebSocketDisconnect:
        manager.disconnect(client_id, websocket)

# Fonction de traitement de fond (Background Task)
async def process_background_task(
    client_id: str, inputType: str, temp_filename: str, rawText: str,
    language: str, model: str, customPrompt: str, whisperPrompt: str,
    original_filename: str
):
    class WebSocketAdapter:
        async def send_text(self, msg: str):
            await manager.send_log(msg, client_id)

    ws_adapter = WebSocketAdapter()
    transcript = ""
    started = time.time()

    try:
        if inputType == "audio":
            try:
                transcript = await audio2reu.transcribe_audio(
                    temp_filename, language=language,
                    websocket=ws_adapter, whisper_prompt=whisperPrompt
                )
            finally:
                if temp_filename and os.path.exists(temp_filename):
                    await asyncio.to_thread(os.remove, temp_filename)
            if not transcript.strip():
                raise RuntimeError("La transcription est vide (audio silencieux ou illisible ?).")
        else:
            transcript = rawText
            await ws_adapter.send_text("📝 Texte brut reçu directement.")

        summary = await audio2reu.generate_compte_rendu(
            transcript, model_key=model, custom_prompt=customPrompt, websocket=ws_adapter
        )

        await ws_adapter.send_text(f"🚀 Traitement terminé en {time.time() - started:.0f} s ! Envoi du résultat...")

        result_html = templates.get_template("result.html").render({
            "filename": original_filename,
            "transcript": transcript,
            "summary": summary
        })

        await manager.send_json({"type": "result", "html": result_html}, client_id)

    except Exception as e:
        traceback.print_exc()
        # Message JSON typé : le navigateur réactive le bouton pour permettre un nouvel essai
        await manager.send_json({"type": "error", "message": f"❌ ERREUR SERVEUR : {e}"}, client_id)

@app.post("/process")
async def process_data(
    background_tasks: BackgroundTasks,
    username: str = Depends(check_auth), # <--- Protection ici aussi
    client_id: str = Form(...),
    inputType: str = Form(...),
    file: UploadFile = File(None),
    rawText: str = Form(None),
    language: str = Form("fr"),
    model: str = Form("gemma"),
    customPrompt: str = Form(None),
    whisperPrompt: str = Form(None)
):
    temp_filename = None
    original_filename = "Texte brut"

    if inputType == "audio":
        if not file or not file.filename:
            return JSONResponse({"error": "Aucun fichier fourni"}, status_code=400)

        original_filename = file.filename
        ext = os.path.splitext(file.filename)[1]
        temp_filename = os.path.join(tempfile.gettempdir(), f"temp_{uuid.uuid4()}{ext}")

        try:
            with open(temp_filename, "wb") as buffer:
                await asyncio.to_thread(shutil.copyfileobj, file.file, buffer)
        except Exception as e:
            if os.path.exists(temp_filename):
                os.remove(temp_filename)
            return JSONResponse({"error": f"Erreur upload: {str(e)}"}, status_code=500)

    elif not rawText or not rawText.strip():
        return JSONResponse({"error": "Aucun texte fourni"}, status_code=400)

    manager.purge_old()
    background_tasks.add_task(
        process_background_task,
        client_id, inputType, temp_filename, rawText, language,
        model, customPrompt, whisperPrompt, original_filename
    )

    return JSONResponse({"status": "processing_started", "message": "Traitement lancé en arrière-plan"})

# --- MODE DIRECT (pendant l'enregistrement dans le navigateur) ---
LIVE_SEGMENT_MAX_BYTES = 10 * 1024 * 1024

@app.post("/live/segment")
async def live_segment(
    username: str = Depends(check_auth),
    seq: int = Form(...),
    file: UploadFile = File(...),
    direction: str = Form(""),
    language: str = Form("fr"),
    model: str = Form("gemma"),
    whisperPrompt: str = Form(None),
):
    """Reçoit un court segment audio, renvoie sa transcription (et sa traduction si demandée)."""
    ext = os.path.splitext(file.filename or "")[1] or ".webm"
    temp_filename = os.path.join(tempfile.gettempdir(), f"live_{uuid.uuid4()}{ext}")
    try:
        with open(temp_filename, "wb") as buffer:
            await asyncio.to_thread(shutil.copyfileobj, file.file, buffer)
        if os.path.getsize(temp_filename) > LIVE_SEGMENT_MAX_BYTES:
            return JSONResponse({"error": "Segment trop volumineux"}, status_code=413)
        result = await live.process_segment(
            temp_filename, seq, direction=direction, language=language,
            model_key=model, whisper_prompt=whisperPrompt,
        )
        return JSONResponse(result)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e), "seq": seq}, status_code=502)
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

# --- EXPORT ---
EXPORT_MAX_CHARS = 500_000

@app.post("/export/docx")
async def export_docx(
    username: str = Depends(check_auth),
    markdown: str = Form(...),
    title: str = Form(None),
):
    """Convertit le compte rendu (Markdown) en document Word."""
    if len(markdown) > EXPORT_MAX_CHARS:
        return JSONResponse({"error": "Document trop long"}, status_code=413)
    try:
        content = await asyncio.to_thread(export.markdown_to_docx, markdown, title)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
    return Response(
        content,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="compte-rendu.docx"'},
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
