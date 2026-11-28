FROM python:3.13-alpine

RUN apk add --no-cache ffmpeg
# Dossier de travail dans le conteneur
WORKDIR /app

# Dépendances d'abord (versions figées) : cette couche ne change que si requirements.txt change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code dans le conteneur (voir .dockerignore pour les exclusions)
COPY . /app

# Exposition du port 8000
EXPOSE 8000

# Commande de lancement
CMD ["python", "app.py"]
