from flask import Flask


def create_app():
    """Factory that configures and returns the Flask application."""
    app = Flask(__name__, template_folder='templates', static_folder='static')

    from .routes import main_bp
    app.register_blueprint(main_bp)

    return app
