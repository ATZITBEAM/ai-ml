from config.dbconnection import supabase
from gotrue.errors import AuthApiError

def register(username: str, email: str, password: str):
    try:
        response = supabase.auth.sign_up({
            "email": email,
            "password": password,
            "options": {
                "data": {"username": username}
            }
        })
        return {"data": response, "error": None}
        
    except Exception as e:
         return {"data": None, "error": str(e)}
    
def login(email: str, password: str):
    try:
        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password
        })
        # If successful, return the data
        return {"data": response, "error": None}
        
    except AuthApiError as e:
        return {"data": None, "error": e.message}
    except Exception as e:
        return {"data": None, "error": str(e)}
    
def froget_password(email: str):
    try:
        response = supabase.auth.reset_password_for_email(email)
        return {"data": response, "error": None}
    except AuthApiError as e:
        return {"data": None, "error": e.message}
    except Exception as e:
        return {"data": None, "error": str(e)}

