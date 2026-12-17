# Deploy


The two images are built by CI on every pull request and pushed to GitHub Container Registry on every
merge to `main`: `ghcr.io/msbhullar/rag-study-companion-api` and `ghcr.io/msbhullar/rag-study-companion-web`
(tagged `latest` and `sha-<commit>`). Any host that runs containers can serve them:

1. **Database:** any Postgres 16+ with the `vector` extension (Neon, Supabase, AWS RDS, Cloud SQL, or the
   `pgvector/pgvector` image). The app creates the extension and tables on first use.
2. **API:** run the `api` image with `DATABASE_URL`, `OPENAI_API_KEY` and `CORS_ORIGINS=<frontend URL>`.
   It listens on `$PORT` (default 8000), has a `/health` check, and keeps the learner model in `/app/data`
   (attach a persistent disk there). Load documents once with
   `docker run --rm -e DATABASE_URL=... ghcr.io/msbhullar/rag-study-companion-api python ingest.py`.
3. **Frontend:** the browser calls the API directly, and Next.js bakes `NEXT_PUBLIC_API_URL` in at build time.
   Set the repository variable `PUBLIC_API_URL` (Settings > Secrets and variables > Actions > Variables)
   to the API's public URL so CI builds the `web` image for it, or deploy `frontend/` to Vercel with that
   environment variable.

On a single VM, `docker compose up -d` with `PUBLIC_API_URL` and `CORS_ORIGINS` set in the shell is enough.
Platforms such as Render, Railway, Fly.io or Google Cloud Run can run each image as its own service.
Images pushed to GHCR start private; make them public in the package settings if your host pulls without credentials.

---

