from fastapi import FastAPI,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.iris_project.pipelines.prediction import FlowerPredictor

app = FastAPI(title='Flower Predictor Project')

predictor = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:8000','*'],
    allow_credentials = True,
    allow_methods = ['*'],
    allow_headers=['*']
    
) 
@app.on_event("startup")
async def load_model():
    global predictor
    try:
        predictor = FlowerPredictor()
        print('Model loaded successfully')
    except Exception as e:
        print(f'Model loaded failed {e}')
@app.get('/')
async def root():
    return {'message':'Flower predictor api'}
@app.get('/health')
async def health():
    return {"status": "healthy", "model_loaded": predictor is not None}

@app.post("/predict")
async def predict(features:dict):
    if predictor is None:
        raise HTTPException(status_code=500,detail='Model is not loaded')
    try:
        result = predictor.prediction(features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))
        
        