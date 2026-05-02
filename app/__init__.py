"""Flask application factory."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask

from app.models.database import db
from app.routes.api import api_bp
from app.routes.web import web_bp


def _project_path(path_value: str) -> str:
    """Resolve relative app paths from the project root."""
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str(Path(__file__).resolve().parents[1] / path)


def create_app() -> Flask:
    """Create and configure the Flask app."""
    load_dotenv()
    flask_app = Flask(__name__)
    flask_app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev")
    flask_app.config["UPLOAD_FOLDER"] = _project_path(os.getenv("UPLOAD_FOLDER", "uploads"))
    flask_app.config["OUTPUT_FOLDER"] = _project_path(os.getenv("OUTPUT_FOLDER", "outputs"))
    flask_app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL", "sqlite:///plastic_predictions.db")
    flask_app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    Path(flask_app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(flask_app.config["OUTPUT_FOLDER"]).mkdir(parents=True, exist_ok=True)

    db.init_app(flask_app)
    with flask_app.app_context():
        db.create_all()

    flask_app.register_blueprint(web_bp)
    flask_app.register_blueprint(api_bp)
    return flask_app
