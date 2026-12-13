from pathlib import Path
import gradio as gr
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet34
import db

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "Models"
CENSOR_MODEL_PATH = MODEL_DIR / "Brain_Tumor_MRI_Censor.pth"
MAIN_MODEL_PATH = MODEL_DIR / "Brain_Tumor_MRI_2.pth"

# Match ImageFolder's class order used while training ResNet34.
TUMOR_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
BRAIN_MRI_CLASS_IDX = 1000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
  if isinstance(checkpoint, dict):
    for key in ("model_state_dict", "state_dict", "model"):
      if key in checkpoint and isinstance(checkpoint[key], dict):
        return checkpoint[key]
  if isinstance(checkpoint, dict):
    return checkpoint
  raise ValueError("Չհաջողվեց կարդալ մոդելի կշիռները (state_dict)։")


def load_censor_model() -> nn.Module:
  model = resnet34(weights=None)
  model.fc = nn.Linear(model.fc.in_features, 1002)
  checkpoint = torch.load(
      CENSOR_MODEL_PATH, map_location=device, weights_only=False
  )
  model.load_state_dict(_extract_state_dict(checkpoint))
  model.to(device).eval()
  return model


def load_main_tumor_model() -> nn.Module:
  model = resnet34(weights=None)
  model.fc = nn.Linear(model.fc.in_features, len(TUMOR_CLASSES))
  checkpoint = torch.load(
      MAIN_MODEL_PATH, map_location=device, weights_only=True
  )
  model.load_state_dict(_extract_state_dict(checkpoint))
  model.to(device).eval()
  return model


censor_model = load_censor_model()
main_tumor_model = load_main_tumor_model()


def is_brain_mri(img_tensor: torch.Tensor) -> bool:
  with torch.no_grad():
    logits = censor_model(img_tensor)
    pred_idx = int(logits.argmax(dim=1).item())
    return pred_idx == BRAIN_MRI_CLASS_IDX


def predict_tumor_probabilities(img_tensor: torch.Tensor) -> list[tuple[str, float]]:
  with torch.no_grad():
    logits = main_tumor_model(img_tensor)
    probs = torch.softmax(logits, dim=1)[0]
    items = [
        (TUMOR_CLASSES[i], float(probs[i].item()))
        for i in range(len(TUMOR_CLASSES))
    ]
    items.sort(key=lambda pair: pair[1], reverse=True)
    return items


def format_result(items: list[tuple[str, float]]) -> str:
  top_label, top_prob = items[0]
  lines = [f"Prediction` {top_label} ({top_prob:.1%})", ""]
  for label, prob in items:
    lines.append(f"• {label}: {prob:.1%}")
  return "\n".join(lines)


def analyze_mri(image: Image.Image | None, request: gr.Request) -> str:
  if image is None:
    return "Please install a Brain MRI image"

  session_token = request.cookies.get("brain_mri_session") if request else None
  user_name_id = db.get_session_user(session_token)
  img_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

  if not is_brain_mri(img_tensor):
    result = "This is not Brain MRI"
    if user_name_id is not None:
      try:
        db.add_history_image(
            user_name_id,
            image,
            {"status": "rejected", "reason": "not_mri_image"},
        )
      except Exception as exc:
        print(f"Could not save rejected image history ({type(exc).__name__}).")
        result += " (The image could not be saved to your history.)"
    return result

  tumor_items = predict_tumor_probabilities(img_tensor)
  result = format_result(tumor_items)
  if user_name_id is not None:
    prediction = {
        "status": "accepted",
        "probabilities": {label: probability for label, probability in tumor_items},
    }
    try:
      db.add_history_image(user_name_id, image, prediction)
    except Exception as exc:
      print(f"Could not save accepted image history ({type(exc).__name__}).")
      result += "\n\nThe prediction completed, but could not be saved to your history."
  return result


demo = gr.Interface(
    fn=analyze_mri,
    inputs=gr.Image(type="pil", label="Վերբեռնել Brain MRI նկար"),
    outputs=gr.Textbox(label="Արդյունք", lines=7),
    title="Brain Tumor Classifier",
)

if __name__ == "__main__":
  import webbrowser
  import threading

  import uvicorn
  from fastapi import FastAPI
  from fastapi.staticfiles import StaticFiles
  from fastapi import HTTPException, Request
  from fastapi.responses import FileResponse, JSONResponse
  from pydantic import BaseModel, Field

  website_dir = PROJECT_DIR / "WebSite"
  db.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
  host = "127.0.0.1"
  port = 8000
  app = gr.mount_gradio_app(FastAPI(), demo, path="/model", footer_links=[])

  class RegisterPayload(BaseModel):
    name: str = Field(min_length=1, max_length=50)
    gmail: str
    password: str = Field(min_length=8)

  class LoginPayload(BaseModel):
    gmail: str
    password: str

  def set_auth_cookie(response: JSONResponse, token: str, request: Request) -> None:
    response.set_cookie(
        "brain_mri_session",
        token,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
        path="/",
    )

  @app.post("/api/register")
  def api_register(payload: RegisterPayload, request: Request):
    try:
      user = db.register_user(payload.name, payload.gmail, payload.password)
    except ValueError as exc:
      raise HTTPException(status_code=400, detail=str(exc)) from exc
    except db.DatabaseConfigurationError as exc:
      raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
      print(f"Account registration failed ({type(exc).__name__}).")
      raise HTTPException(
          status_code=503,
          detail="Could not reach the account database. Check its connection settings.",
      ) from exc
    token = db.create_session(user["name_id"])
    response = JSONResponse({"user": user})
    set_auth_cookie(response, token, request)
    return response

  @app.post("/api/login")
  def api_login(payload: LoginPayload, request: Request):
    try:
      user = db.authenticate_user(payload.gmail, payload.password)
    except db.InvalidCredentialsError as exc:
      raise HTTPException(status_code=401, detail=str(exc)) from exc
    except db.DatabaseConfigurationError as exc:
      raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
      print(f"Account login failed ({type(exc).__name__}).")
      raise HTTPException(
          status_code=503,
          detail="Could not reach the account database. Check its connection settings.",
      ) from exc
    token = db.create_session(user["name_id"])
    response = JSONResponse({"user": user})
    set_auth_cookie(response, token, request)
    return response

  @app.post("/api/logout")
  def api_logout(request: Request):
    db.delete_session(request.cookies.get("brain_mri_session"))
    response = JSONResponse({"ok": True})
    response.delete_cookie("brain_mri_session", path="/")
    return response

  @app.get("/api/me")
  def api_me(request: Request):
    name_id = db.get_session_user(request.cookies.get("brain_mri_session"))
    if name_id is None:
      raise HTTPException(status_code=401, detail="Please log in.")
    try:
      user = db.get_user(name_id)
    except Exception as exc:
      print(f"Account lookup failed ({type(exc).__name__}).")
      raise HTTPException(status_code=503, detail="Account database is unavailable.") from exc
    if user is None:
      db.delete_session(request.cookies.get("brain_mri_session"))
      raise HTTPException(status_code=401, detail="Please log in again.")
    return {"user": user}

  @app.get("/api/history")
  def api_history(request: Request):
    name_id = db.get_session_user(request.cookies.get("brain_mri_session"))
    if name_id is None:
      raise HTTPException(status_code=401, detail="Please log in.")
    try:
      history = db.get_user_history(name_id)
    except Exception as exc:
      print(f"History lookup failed ({type(exc).__name__}).")
      raise HTTPException(status_code=503, detail="History database is unavailable.") from exc
    for item in history:
      item["image_url"] = f"/api/history/{item['id']}/image"
    return {"history": history}

  @app.get("/api/history/{history_id}/image")
  def api_history_image(history_id: int, request: Request):
    name_id = db.get_session_user(request.cookies.get("brain_mri_session"))
    if name_id is None:
      raise HTTPException(status_code=401, detail="Please log in.")
    try:
      image_path = db.get_history_image_path(name_id, history_id)
    except Exception as exc:
      print(f"History image lookup failed ({type(exc).__name__}).")
      raise HTTPException(status_code=503, detail="History database is unavailable.") from exc
    if image_path is None:
      raise HTTPException(status_code=404, detail="History image was not found.")
    return FileResponse(image_path, media_type="image/png")

  app.mount("/", StaticFiles(directory=str(website_dir), html=True), name="website")

  website_url = f"http://{host}:{port}/"
  print(f"Website is running at {website_url} (Ctrl+C to stop)")
  threading.Timer(1.2, webbrowser.open, args=(website_url,)).start()
  uvicorn.run(app, host=host, port=port)
