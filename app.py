import logging
from flask import Flask, request, jsonify
from config import config
from chains import get_model_response

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)


@app.route("/", methods=["GET"])
def hello_world():
    """Root health check endpoint returning standard greeting."""
    return "Hello, World!"


@app.route("/generate", methods=["POST"])
def generate():
    """
    Primary GenAI inference endpoint.
    Accepts JSON body:
    {
        "model": "granite",
        "message": "I received the wrong product."
    }
    
    Returns structured JSON response:
    {
        "summary": "...",
        "sentiment": 25,
        "response": "..."
    }
    """
    if not request.is_json:
        return jsonify({
            "error": "Request body must be valid JSON"
        }), 400

    data = request.get_json()
    if not isinstance(data, dict):
        return jsonify({
            "error": "Invalid JSON format"
        }), 400

    model_name = data.get("model")
    user_message = data.get("message")

    # Validate required parameters
    if not user_message or not model_name:
        return jsonify({
            "error": "Missing message or model selection"
        }), 400

    try:
        response = get_model_response(
            model_name=str(model_name).strip(),
            user_message=str(user_message).strip()
        )
        return jsonify(response), 200

    except ValueError as ve:
        logger.warning(f"Validation error during generation: {ve}")
        return jsonify({
            "error": f"Schema validation error: {str(ve)}"
        }), 422

    except Exception as e:
        logger.error(f"Internal generation error: {e}", exc_info=True)
        return jsonify({
            "error": "An error occurred while generating the AI response. Please check server logs."
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=config.PORT,
        debug=config.DEBUG
    )
