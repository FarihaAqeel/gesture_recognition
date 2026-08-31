from flask import Flask, render_template, Response, jsonify
from database import Session, Gesture
from detection import generate_frames  # Import the function

app = Flask(__name__)

# Database session
session = Session()

# Route for live video feed
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Route to fetch gesture logs
@app.route('/logs')
def logs():
    gestures = session.query(Gesture).order_by(Gesture.timestamp.desc()).limit(10).all()
    logs = [{"timestamp": g.timestamp.strftime('%Y-%m-%d %H:%M:%S'), "gesture": g.gesture} for g in gestures]
    return jsonify(logs)

# Route to fetch gesture statistics
@app.route('/stats')
def stats():
    from sqlalchemy import func
    counts = session.query(Gesture.gesture, func.count(Gesture.id)).group_by(Gesture.gesture).all()
    total = session.query(func.count(Gesture.id)).scalar()
    return jsonify({"counts": {g: c for g, c in counts}, "total": total or 0})

# Main route to render the dashboard
@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
