# 3d-webui (FastAPI + React + three.js)

업로드한 이미지를 단일 뷰(depth 추정)로 3D 메쉬/포인트클라우드/셰이딩 이미지로 변환하여 미리보기합니다.

## 구조
```
3d-webui/
├─ backend/           # FastAPI (Python)
│  ├─ app.py
│  └─ requirements.txt
└─ frontend/          # React + Vite + three.js
   ├─ index.html
    ├─ package.json
   └─ src/
      ├─ main.jsx
      └─ App.jsx
```

## 실행
### 1) 백엔드
```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

### 2) 프론트엔드
```bash
cd frontend
npm i
npm run dev -- --port 5173
# 브라우저: http://localhost:5173
```

> 백엔드 주소 변경: `frontend/.env`에 `VITE_BACKEND=http://localhost:8000` 추가

## IntelliJ 임포트
- **File → New → Project from Existing Sources...** 로 `3d-webui` 폴더 선택
- 백엔드는 Python SDK(Plugin 설치 필요) 설정 후 `backend/app.py`를 Uvicorn 구성으로 실행
- 프론트는 npm(혹은 Node.js plugin)으로 `frontend` 디렉터리에서 `npm run dev` 실행

## 참고
- 첫 실행 시 MiDaS 모델이 torch.hub를 통해 다운로드됩니다(용량 큼).
- GPU가 있으면 자동 사용(CUDA). 없으면 CPU로 동작합니다.
