# Impressions Generator v2 — Foundry SDK 1.x (No MAF)

> **This variant uses Azure AI Foundry SDK 1.x (`azure-ai-ml`) only.
> Microsoft Agent Framework (MAF) is explicitly NOT used.**
>
> ⚠️ **Note:** Foundry SDK 1.x (`azure-ai-ml`) may be deprecated in the future
> in favour of SDK 2.x (`azure-ai-projects`). This variant intentionally
> targets SDK 1.x for environments that have not yet migrated.

A healthcare radiology/oncology AI application that generates clinical report
sections (findings, impressions, recommendations) in each doctor's unique
writing style, powered by a **multi-agent pipeline** built with
**plain Python orchestration** and **Azure AI Foundry SDK 1.x** for workspace
connection management.

## Architecture

```
User → FastAPI → Python Supervisor (plain orchestrator, no MAF)
                    ├── Style Analyst Agent  ──► Cosmos DB
                    ├── Clinical RAG Agent   ──► Azure AI Search
                    ├── Report Writer Agent  ──► Azure OpenAI (GPT-5.2)
                    ├── Grounding Agent      ──► Azure OpenAI (validation)
                    └── Clinical Reviewer    ──► Azure OpenAI (peer review)
                    
                    ──► Foundry SDK 1.x (azure-ai-ml MLClient)
                    ──► OpenTelemetry (audit, monitoring)
```

### Agents

| Agent | Role | Pattern |
|---|---|---|
| Style Analyst | Extracts & maintains doctor writing style profiles | Tool Agent |
| Clinical RAG | Searches Azure AI Search for relevant historical notes | Tool Agent |
| Report Writer | Generates findings/impressions/recommendations | Core LLM Agent |
| Grounding Validator | AI-powered grounding check with confidence scores | Peer Review |
| Clinical Reviewer | Reviews for medical accuracy & style adherence | Peer Review |
| Supervisor | Orchestrates pipeline, decides accept/revise | Plain Python Supervisor |

## SDK Variant Notes

| Aspect | This variant (Foundry SDK 1.x) |
|---|---|
| **SDK package** | `azure-ai-ml>=1.22.0` |
| **Agent framework** | None — plain Python classes |
| **Workspace discovery** | `MLClient.connections.list()` |
| **Inference** | Standard `openai` Python client |
| **MAF dependency** | ❌ NOT used |

## Tech Stack

- **Backend:** Python 3.11, FastAPI, Azure AI Foundry SDK 1.x (`azure-ai-ml`)
- **Frontend:** Next.js 14, React 18, TailwindCSS
- **AI:** Azure OpenAI GPT-5.2 (swedencentral)
- **Data:** Azure Cosmos DB, Azure AI Search, Azure Blob Storage
- **Infra:** Bicep IaC, Azure Container Apps, Azure Static Web Apps
- **Observability:** OpenTelemetry, Azure Monitor, Application Insights
- **Auth:** Microsoft Entra ID (Azure AD)
- **CI/CD:** GitHub Actions

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- Azure CLI
- Azure subscription with OpenAI access

### Backend
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env  # Configure Azure credentials
uvicorn app.main:app --reload
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Deploy
```bash
# Step-by-step deployment with progress checks
./infrastructure/scripts/deploy.ps1 -Environment dev
```

## Deployment Guide

See [DEPLOYMENT.md](DEPLOYMENT.md) for the complete step-by-step deployment
guide with progress checks for each component, roles & permissions setup,
and troubleshooting.

## Testing

```bash
# Backend tests
cd backend && pytest tests/ --cov=app

# Frontend tests
cd frontend && npm test

# E2E tests
cd tests && npx playwright test

# Integration tests
cd tests/integration && pytest
```

## License

MIT
