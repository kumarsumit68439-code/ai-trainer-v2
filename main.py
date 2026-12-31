import json, os, re, secrets, tempfile, uuid
from urllib.parse import quote, urlencode
import httpx, modal
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware
from together import Together

CID, CSECRET = os.environ["GITHUB_CLIENT_ID"], os.environ["GITHUB_CLIENT_SECRET"]
ALLOWED = {u.strip().lower() for u in os.environ["ALLOWED_USERS"].split(",")}
app = FastAPI()
app.add_middleware(SessionMiddleware, secret_key=os.environ["SESSION_SECRET"], same_site="lax",
                   https_only=os.getenv("HTTPS_ONLY", "1") == "1")
# Vercel serverless hai, isliye data Modal Dict me rehta hai
TOKENS = modal.Dict.from_name("ai-trainer-sessions", create_if_missing=True)
JOBS = modal.Dict.from_name("ai-trainer-jobs", create_if_missing=True)

def user(req):
    s = TOKENS.get(req.session.get("sid"))
    if not s:
        raise HTTPException(401, "GitHub se login karo")
    return s

def gh(token, path, raw=False):
    accept = "application/vnd.github.raw+json" if raw else "application/vnd.github+json"
    r = httpx.get("https://api.github.com" + path, timeout=30,
                  headers={"Authorization": f"Bearer {token}", "Accept": accept})
    if r.status_code >= 400:
        raise HTTPException(400, f"GitHub error {r.status_code}")
    return r.text if raw else r.json()

def check_repo(repo):
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo) or repo.endswith(".."):
        raise HTTPException(400, "Galat repo naam")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.get("/")
@app.get("/main.py")
def home():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))

@app.get("/login")
def login(req: Request):
    req.session["state"] = secrets.token_urlsafe(24)
    return RedirectResponse("https://github.com/login/oauth/authorize?" +
                            urlencode({"client_id": CID, "state": req.session["state"]}))

@app.get("/callback")
def callback(req: Request, code: str, state: str):
    if state != req.session.pop("state", None):
        raise HTTPException(400, "Login dobara karo")
    r = httpx.post("https://github.com/login/oauth/access_token", headers={"Accept": "application/json"},
                   data={"client_id": CID, "client_secret": CSECRET, "code": code}).json()
    token = r.get("access_token")
    if not token:
        raise HTTPException(400, "GitHub login fail")
    name = gh(token, "/user")["login"]
    if name.lower() not in ALLOWED:
        raise HTTPException(403, "Aapko access nahi hai")
    req.session["sid"] = secrets.token_urlsafe(24)
    TOKENS[req.session["sid"]] = {"token": token, "login": name}
    return RedirectResponse("/")

@app.get("/api/repos")
def repos(req: Request):
    u = user(req)
    return {"user": u["login"], "repos": [r["full_name"] for r in gh(u["token"], "/user/repos?per_page=100&sort=updated")]}

@app.get("/api/files")
def files(req: Request, repo: str):
    check_repo(repo)
    tree = gh(user(req)["token"], f"/repos/{repo}/git/trees/HEAD?recursive=1")["tree"]
    return [f["path"] for f in tree if f["type"] == "blob" and f["path"].endswith(".jsonl")]

class Train(BaseModel):
    repo: str
    path: str
    provider: str
    model: str
    epochs: int = 3
    api_key: str = ""

def parse(text):
    try:
        rows = [{"messages": json.loads(l)["messages"]} for l in text.splitlines() if l.strip()]
        ok = all(m["role"] and isinstance(m["content"], str) for r in rows for m in r["messages"])
    except (ValueError, KeyError, TypeError):
        ok, rows = False, []
    if not ok or not 10 <= len(rows) <= 5000:
        raise HTTPException(400, "JSONL me 10 se 5000 lines chahiye, har line me messages")
    return rows

@app.post("/api/train")
def train(req: Request, t: Train):
    u = user(req)
    check_repo(t.repo)
    if not 1 <= t.epochs <= 10 or not re.fullmatch(r"[\w.-]+/[\w.-]+", t.model):
        raise HTTPException(400, "Model ya epochs galat hai")
    rows = parse(gh(u["token"], f"/repos/{t.repo}/contents/{quote(t.path)}", raw=True))
    job = uuid.uuid4().hex
    info = {"owner": u["login"], "provider": t.provider, "model": t.model}
    if t.provider == "free":
        call = modal.Function.from_name("ai-trainer", "train").spawn(job, t.model, rows, t.epochs)
        info["ref"] = call.object_id
    elif t.provider == "huggingface" and t.api_key:
        info["ref"] = "hf-ready"
        info["hf_token"] = t.api_key
    elif t.provider == "together" and t.api_key:
        client = Together(api_key=t.api_key)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
            f.flush()
            up = client.files.upload(file=f.name, purpose="fine-tune")
        ft = client.fine_tuning.create(training_file=up.id, model=t.model, n_epochs=t.epochs, lora=True)
        info["ref"] = ft.id
    else:
        raise HTTPException(400, "API key daalo")
    JOBS[job] = info
    return {"job": job}

def mine(req, job):
    info = JOBS.get(job)
    if not info or info["owner"] != user(req)["login"]:
        raise HTTPException(404, "Job nahi mila")
    return info

class Status(BaseModel):
    api_key: str = ""

@app.post("/api/jobs/{job}")
def status(req: Request, job: str, s: Status):
    info = mine(req, job)
    if info["provider"] == "huggingface":
        return {"status": "completed", "message": "Hugging Face model chat ke liye ready hai!"}
    if info["provider"] == "together":
        ft = Together(api_key=s.api_key).fine_tuning.retrieve(info["ref"])
        return {"status": str(ft.status), "output": getattr(ft, "x_model_output_name", None) or getattr(ft, "output_name", None)}
    try:
        res = modal.FunctionCall.from_id(info["ref"]).get(timeout=0)
    except TimeoutError:
        return {"status": "running"}
    except Exception as e:
        return {"status": "failed", "error": str(e)[:300]}
    return {"status": "completed", **res}

class Chat(BaseModel):
    job: str
    prompt: str
    api_key: str = ""

@app.post("/api/chat")
def chat(req: Request, c: Chat):
    info = mine(req, c.job)
    if info["provider"] == "huggingface":
        tok = c.api_key or info.get("hf_token", "")
        r = httpx.post(
            "https://huggingface.co",
            headers={"Authorization": f"Bearer {tok}"},
            json={"model": info["model"], "messages": [{"role": "user", "content": c.prompt[:2000]}], "max_tokens": 256},
            timeout=60
        )
        if r.status_code >= 400:
            raise HTTPException(400, f"HF Error: {r.text[:200]}")
        return {"reply": r.json()["choices"][0]["message"]["content"]}
    if info["provider"] != "free":
        raise HTTPException(400, "Together model ko Together par test karo")
    return {"reply": modal.Function.from_name("ai-trainer", "generate").remote(c.job, c.prompt[:2000])}
