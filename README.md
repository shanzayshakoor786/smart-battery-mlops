
    py -3.11 -m venv venv
    .\venv\Scripts\python -m pip install -r requirements.txt
    pip install -r requirements.txt
    python -m src.train
    python -m pytest -q
    streamlit run app.py


    uvicorn api:app --reload
    (browser: http://127.0.0.1:8000/docs)

Monitoring: `python -m src.monitor`
Docker (optional): `docker build -t battery .` then `docker run -p 8501:8501 battery`
Deploy: GitHub par push karein, render.com > New > Blueprint > repo select karein.
Notebook: notebooks/battery_project.ipynb (cells upar se neeche chalayein).
