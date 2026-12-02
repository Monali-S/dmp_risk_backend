# Risk Dashboard (frontend)

React + Vite dashboard for the dmp_risk_backend API.

## Run locally
1. Install Node.js LTS from https://nodejs.org
2. Start the backend:  `uvicorn app.main:app --reload`  (from the backend folder)
3. In this folder:
   npm install
   npm run dev
4. Open http://localhost:5173

## Point it at a deployed backend
Copy `.env.example` to `.env` and set `VITE_API_URL` to the backend URL.
On Vercel set the same variable under Project Settings > Environment Variables.

## Needs these backend endpoints
GET /health, GET /missions/summary, GET /missions/{id},
POST /missions/{id}/predict?uncertainty=true, POST /missions/{id}/whatif,
POST /missions/{id}/compare?n_sim=N, POST /benchmark
