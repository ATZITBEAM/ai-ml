from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from controller.users import froget_password, register, login
router = APIRouter(
    prefix="/users",
    tags=["Users"]
)
# 1. Define your schemas
class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
# 3. Define your endpoints
@router.post("/register")
def register_user(request: RegisterRequest):
    result = register(request.username, request.email, request.password)
    if result["error"]:
        raise HTTPException(
            status_code=400, 
            detail=result["error"]
        )
    
    return result["data"]

class LoginRequest(BaseModel):
    email: str
    password: str

@router.post("/login")
def login_user(request: LoginRequest):

    result = login(request.email, request.password)
    
    if result["error"]:
        raise HTTPException(status_code=401, detail=result["error"])
        
    return {
        "message": "Login successful",
        "data": result["data"]
    }

class ForgotPasswordRequest(BaseModel):
    email: str

@router.post("/forgot-password")
def forgot_password(request: ForgotPasswordRequest):
    result = froget_password(request.email)
    
    if result["error"]:
        raise HTTPException(status_code=400, detail=result["error"])
        
    return {
        "message": "Password reset email sent",
        "data": result["data"]
    }