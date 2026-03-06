from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import subprocess
import sys

app = FastAPI()

# allow frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/predict/{symbol}")
def predict(symbol: str):

    result = subprocess.run(
        [sys.executable, "predict.py", symbol],
        capture_output=True,
        text=True
    )

    output = result.stdout

    lines = []
    for line in output.split("\n"):
        if "Day" in line:
            lines.append(line)

    clean_output = "\n".join(lines)

    return {"prediction": clean_output}