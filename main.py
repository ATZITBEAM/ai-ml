from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from Router.users import router 
from Router.chat import router as chat_router

app = FastAPI()


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      
    allow_credentials=True,        
    allow_methods=["*"],           
    allow_headers=["*"],            
)

# Include the router
app.include_router(router)
app.include_router(chat_router)

@app.get("/")
def read_root():
    return {"Hello": "World"}
