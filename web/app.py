from flask import Flask, render_template, Response, jsonify
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataset.predict_core import process_frame, latest_result

app = Flask(__name__)

def generate_frames():
    while True:
        frame = process_frame()
        if frame is None:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def landing():
    return render_template("landing.html")


@app.route('/translator')
def translator():
    return render_template("translator.html")


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/prediction_data')
def prediction_data():
    return jsonify(latest_result)


if __name__ == "__main__":
    app.run(debug=True)
