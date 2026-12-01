
# Quantum-Key-Distribution
basic implementation of QKD
=======
# BB84 Security Testing Engine

A simulator for the BB84 quantum key distribution protocol, with a noisy and lossy channel, an
intercept-resend eavesdropper, statistical security analysis, key distillation (Cascade error
correction and Toeplitz privacy amplification), and AES-GCM encryption keyed by the result. It is
exposed through a FastAPI service and is fully seedable, so every experiment is reproducible.

> **Scope.** This is a simulator for learning, testing and research. It does not talk to quantum
> hardware, and the finite-key bound is a simplified engineering estimate, not a composable
> security proof. Do not use it to protect real secrets. The API has no authentication.

## Layout

```
engine/
  app/
    main.py              app factory: create_app(Settings), module-level `app`
    config.py            Settings, read from BB84_* environment variables
    api/                 routes, Pydantic schemas, dependencies
    services/            simulation, security and encryption services; in-memory stores
    core/
      bb84/              bases, states, Alice, Bob, sifting, protocol
      quantum_channel/   noise models, photon loss and dark counts, channel
      attacks/           intercept-resend attack, attack manager and registry
      security/          QBER estimate with confidence bounds, abort decision, key validation
      post_processing/   Cascade, Toeplitz hashing, KeyManager and KeyStore
      encryption/        HKDF-SHA256 key derivation, AES-GCM engine
    utils/               logging and helpers
  tests/                 unit, property, integration and statistical tests
  experiments/BB84.ipynb walkthrough notebook
  Dockerfile  .env.example  requirements*.txt  pytest.ini  ruff.toml
.github/workflows/ci.yml
```

## How a session flows

```
Alice --qubits--> [Eve(s)] --> channel (noise, loss) --> Bob
   sift (matching bases, detected)  ->  disclose a random sample, estimate QBER
   decision: SECURE / INCONCLUSIVE / INSECURE  (abort threshold 11%)
   Cascade error correction  ->  verification tag  ->  Toeplitz privacy amplification
   final key  ->  HKDF  ->  AES-256-GCM
```

* **Decision.** `SECURE` when the one-sided upper confidence bound on QBER is at or below the
  threshold, `INSECURE` when the observed QBER is above it, `INCONCLUSIVE` otherwise (the sample is
  too small to tell). Separately, `eavesdropping_suspected` is raised when the lower confidence
  bound exceeds the expected channel noise, which catches partial attacks well below the threshold.
* **Key length.** `floor(n(1 - h(e_upper)) - leaked - 2 log2(1/eps))`, where `leaked` counts every
  parity bit Cascade reveals plus the 64-bit verification tag.
* **Intercept-resend.** Attacking a fraction `p` of the qubits adds `p/4` to the QBER (25% at
  `p = 1`, 37.5% with two Eves). The analyzer inverts this to estimate how much Eve attacked.

## Quick start

```bash
cd engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000/docs
```

Docker (single worker, because simulation state is held in memory):

```bash
cd engine
docker build -t bb84-engine .
docker run --rm -p 8000:8000 --env-file .env.example bb84-engine
```

### Configuration

All variables are optional; see `engine/.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BB84_ENVIRONMENT` | `development` | Label only |
| `BB84_LOG_LEVEL` | `INFO` | Logging level |
| `BB84_MAX_QUBITS` | `1000000` | Largest simulation a request may ask for |
| `BB84_MAX_STORED_SIMULATIONS` | `100` | Oldest are evicted first |
| `BB84_MAX_STORED_KEYS` | `100` | Oldest are evicted first |
| `BB84_MAX_PLAINTEXT_BYTES` | `1000000` | Encrypt endpoint limit |
| `BB84_CORS_ORIGINS` | empty | Comma-separated origins; empty disables CORS |
| `BB84_DOCS_ENABLED` | `true` | Serve `/docs` and `/openapi.json` |

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/`, `/health` | Service info, liveness |
| POST | `/api/simulation/run` | Run a full session (BB84, analysis, key distillation) |
| GET | `/api/simulation` | List stored simulations |
| GET / DELETE | `/api/simulation/{id}` | Fetch or delete one |
| GET | `/api/attacks` | Attack catalog |
| POST | `/api/attacks/validate` | Check an attack configuration |
| POST | `/api/security/analyze` | Analyze a stored simulation, with optional setting overrides |
| POST | `/api/security/qber` | Estimate QBER from sample counts |
| GET | `/api/security/thresholds` | Abort threshold and confidence defaults |
| GET | `/api/security/keys/{key_id}/validation` | Match and randomness checks for a stored key |
| POST | `/api/encryption/encrypt` | Encrypt with a stored key |
| POST | `/api/encryption/decrypt` | Decrypt with a stored key |
| GET | `/api/encryption/keys` | List key metadata |
| GET / DELETE | `/api/encryption/keys/{id}` | Key metadata, or delete a key |

Key bits never leave the server: responses carry key ids, lengths and counts, and encryption goes
through the id. Errors use one envelope: `{"error": {"code": "...", "message": "..."}}`.

### Example

```bash
# 1. An honest 5 km link with 2% noise
curl -s localhost:8000/api/simulation/run -H 'content-type: application/json' -d '{
  "num_qubits": 60000, "seed": 1,
  "channel": {"fiber_length_km": 5, "noise": [{"type": "depolarizing", "qber": 0.02}]}
}'
# -> security.status "secure", key.key_id "...", key.final_key_length ...

# 2. Encrypt, then decrypt, with that key
curl -s localhost:8000/api/encryption/encrypt -H 'content-type: application/json' \
  -d '{"key_id": "<key_id>", "plaintext": "hello", "context": "session-1"}'
curl -s localhost:8000/api/encryption/decrypt -H 'content-type: application/json' \
  -d '{"key_id": "<key_id>", "message": <message from above>, "salt": "<salt from above>", "context": "session-1"}'

# 3. The same link with Eve attacking every qubit: aborted, no key
curl -s localhost:8000/api/simulation/run -H 'content-type: application/json' -d '{
  "num_qubits": 60000, "seed": 1, "attacks": [{"name": "intercept_resend"}]
}'

# 3b. Eve attacking 20% of the qubits: a key is still distilled, but eavesdropping is flagged
curl -s localhost:8000/api/simulation/run -H 'content-type: application/json' -d '{
  "num_qubits": 100000, "seed": 1,
  "attacks": [{"name": "intercept_resend", "parameters": {"interception_probability": 0.2}}]
}'
```

## Development and testing

```bash
cd engine
pip install -r requirements-dev.txt
ruff check .
pytest                                  # everything, about 30 s
pytest -m "not slow"                    # skip the statistical regression tests
pytest --cov=app --cov-report=term-missing
pytest tests/test_properties.py --hypothesis-profile=thorough   # 500 examples per property
```

| File | What it covers |
| --- | --- |
| `test_bb84.py`, `test_channel.py`, `test_attacks.py` | Protocol, noise and loss models, the attack |
| `test_security.py`, `test_key_processing.py`, `test_aes.py` | Analysis, Cascade, privacy amplification, HKDF and AES-GCM (incl. known-answer vectors) |
| `test_api.py` | Every endpoint, validation and error paths |
| `test_properties.py` | Hypothesis properties: invariants that must hold for any input |
| `test_integration.py` | Whole-stack scenarios: engine sessions, HTTP walkthroughs, Eve sweep, concurrency |
| `test_statistics.py` (`slow`) | QBER, loss and key rates against theory over many seeds |

Seeds are fixed and the statistical tolerances are about five standard errors, so a failure points
to a real regression rather than a lucky draw. Golden snapshots of random streams are deliberately
not used, because numpy does not guarantee its generator streams across versions.

## Notes and limitations

* State (simulations, keys) lives in memory in one process, with capacity limits. Restarting loses it.
* One seed reproduces a run exactly, with a given numpy version. Different numpy versions may draw
  different (statistically equivalent) values.
* Only intercept-resend is implemented as an attack; `AttackManager` and the registry are the
  extension points for others.
* The Docker image and the GitHub Actions workflow were written but not run in the environment
  where this project was built; the test suite itself was run on Python 3.11, 3.12 and 3.13.

