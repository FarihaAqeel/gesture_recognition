from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
import uuid

# Database connection
engine = create_engine("sqlite:///gestures.db", echo=True)  # echo=True for debugging
Base = declarative_base()

class Gesture(Base):
    __tablename__ = "gestures"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))  # Unique UUID
    gesture = Column(String(50), nullable=False)  # Set max length
    timestamp = Column(DateTime, default=datetime.datetime.now)

# Create tables
Base.metadata.create_all(engine)

# Create session factory
Session = sessionmaker(bind=engine)

# Function to save a gesture
def save_gesture(gesture_text):
    session = Session()
    try:
        new_gesture = Gesture(gesture=gesture_text)
        session.add(new_gesture)
        session.commit()
        print("Gesture saved:", gesture_text)
    except Exception as e:
        print("Error saving gesture:", e)
        session.rollback()
    finally:
        session.close()

# Example usage
if __name__ == "__main__":
    save_gesture("Hand detected")
