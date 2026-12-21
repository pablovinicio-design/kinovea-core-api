import os

import uvicorn

uvicorn.run("jointpose_api.app:app", host=os.environ.get("JOINTPOSE_HOST", "127.0.0.1"),
            port=int(os.environ.get("JOINTPOSE_PORT", "5090")))
