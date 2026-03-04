from datetime import date

from flask import Flask, jsonify, request, send_from_directory

from core import database

app = Flask(__name__, static_folder="web", static_url_path="")


@app.route("/")
def dashboard():
    return send_from_directory("web", "index.html")


@app.route("/api/attendance")
def api_attendance():
    target_date = request.args.get("date", date.today().isoformat())
    records = database.get_by_date(target_date)
    return jsonify(records)


@app.route("/api/stats")
def api_stats():
    stats = database.get_stats()
    return jsonify(stats)


def start_server(port: int = 5000):
    database.init()
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
