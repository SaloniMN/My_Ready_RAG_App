
import os
import io
import json
import numpy as np
from typing import List
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from rag_pdf import RAG


app = FastAPI()