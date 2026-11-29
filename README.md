# Password Strength App (FastAPI + HTML)

## Structure
password-app/
├── backend/
│   ├── main.py
│   ├── password_model.pkl
│   ├── password_model.h5
│   └── requirements.txt
└── frontend/
    └── index.html

## Run
cd backend
pip install -r requirements.txt
uvicorn main:app --reload

Browser me kholo: http://127.0.0.1:8000
API docs:         http://127.0.0.1:8000/docs
