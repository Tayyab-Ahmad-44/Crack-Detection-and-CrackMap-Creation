
import uvicorn
import nest_asyncio
from fastapi import FastAPI
from config import Config
from api.routes import router
from pyngrok import ngrok


# Initialize FastAPI app
app = FastAPI(
    title=Config.API_TITLE,
    description=Config.API_DESCRIPTION,
    version="1.0.0"
)

# Include API routes
app.include_router(router)


# Create storage directory
Config.create_storage_directory()



def setup_ngrok():
    """Setup ngrok tunnel if enabled"""
    if Config.USE_NGROK and Config.NGROK_AUTH_TOKEN:
        try:
            ngrok.set_auth_token(Config.NGROK_AUTH_TOKEN)
            nest_asyncio.apply()
            
            # Open ngrok tunnel
            public_url = ngrok.connect(Config.PORT)
            print(f"Public URL: {public_url}")
            return True
        except ImportError:
            print("pyngrok not installed. Install with: pip install pyngrok")
            return False
        except Exception as e:
            print(f"Error setting up ngrok: {e}")
            return False
    return False



def main():
    """Main application entry point"""
    print("Starting Crack Detection API...")
    
    # Setup ngrok if enabled
    setup_ngrok()
    
    # Run the application
    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        log_level="info"
    )


if __name__ == "__main__":
    main()
