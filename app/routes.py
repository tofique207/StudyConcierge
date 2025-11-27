from flask import Blueprint, render_template, request
from .agent import StudyConciergeAgent

main_bp = Blueprint('main', __name__)
agent = StudyConciergeAgent(use_google=True)  # enable Google retrieval


@main_bp.route('/', methods=['GET', 'POST'])
def index():
    """Render the search form and handle query submissions."""
    result = None
    citation = None
    if request.method == 'POST':
        query = request.form.get('query', '').strip()
        if query:
            res = agent.query(query)
            result = res["summary"].strip() if res["summary"] else None
            citation = res["citation"].strip() if res["citation"] else None
    return render_template('index.html', result=result, citation=citation)
