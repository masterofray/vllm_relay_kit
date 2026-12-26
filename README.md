# `vllm_relay_kit` — Server AI vLLM di Colab / Kaggle Free GPU

Repository ini memisahkan seluruh logika server **Kilo AI Server** ke dalam paket modular bertingkat di `src/vllm_relay/`, sehingga notebook `notebook/Kilo_AI_Server.ipynb` tetap bersih, ringan, dan mudah kita kelola.

Server berjalan penuh di GPU Google Colab atau Kaggle, sementara laptop kita hanya perlu mengakses URL HTTPS tunnel publik menggunakan API key sebagai password.

---

## Arsitektur Singkat

```text
Google Colab / Kaggle (GPU Runtime)                    Laptop Kita
┌────────────────────────────────────────────┐        ┌──────────────────────────┐
│ notebook/Kilo_AI_Server.ipynb              │        │ client/local_relay_client.sh           │
│   └─ import dari src/vllm_relay/          │        │   atau SDK OpenAI / curl │
│        1. core/    (config, secret, token) │        │                          │
│        2. server/  (vLLM + Auth Gateway)   │◄──────►│ Base URL: <tunnel>/v1    │
│        3. network/ (CF → ngrok → zrok)     │ HTTPS  │ Auth: Bearer <API_KEY>   │
│        4. monitor/ (watchdog + auto-kill)  │        │                          │
└────────────────────────────────────────────┘        └──────────────────────────┘
```

Port `8000` milik **vLLM** selalu dikunci pada loopback privat (`127.0.0.1`). Tunnel publik hanya terhubung ke **Authenticated Gateway** yang mewajibkan `Authorization: Bearer <API_KEY>` atau `X-API-Key: <API_KEY>`.

---

## Struktur Repository

```text
vllm_relay_kit/
├── .env                         # Contoh variabel konfigurasi (tanpa secret)
├── .gitignore                   # Mengecualikan .env, API key, log, dan binary tunnel
├── .github/workflows/
│   └── validation.yml           # CI otomatis (pytest, bash -n, validasi notebook)
├── LICENSE
├── pyproject.toml               # Konfigurasi paket src-layout (vllm_relay)
├── README.md
├── client/
│   └── local_relay_client.sh                  # Launcher Kilo CLI/TUI dari laptop
├── notebook/
│   ├── Kilo_AI_Server.ipynb     # Notebook orkestrasi ringan (pilih branch fleksibel)
│   └── requirements.txt         # Dependensi ringan non-vLLM
├── src/vllm_relay/
│   ├── __init__.py
│   ├── core/                    # Layer 1: fondasi
│   │   ├── config.py            # ServerConfig, GPUInfo, MODEL_SPECS, infer_model_spec
│   │   ├── logging_utils.py     # setup_logger, send_alert, tail_file
│   │   ├── secrets.py           # detect_platform & read_secret (Colab/Kaggle/Env)
│   │   └── token.py             # TokenConfig, ApiTokenGenerator, resolve_gateway_token
│   ├── server/                  # Layer 2: inference & gateway
│   │   ├── vllm_installer.py    # VLLMPackageInstaller (uv pip di Colab / pip di Kaggle)
│   │   ├── vllm_runner.py       # VLLMCommandBuilder, VLLMHealthClient, launch_best_model
│   │   └── gateway.py           # Proxy terautentikasi OpenAI (/v1/*) & Ollama (/api/*)
│   ├── network/                 # Layer 3: tunnel fallback
│   │   └── tunnel.py            # TunnelManager (cloudflare → ngrok → zrok)
│   └── monitor/                 # Layer 4: watchdog & auto-kill
│       ├── watchdog.py          # ServiceWatchdog (auto-restart proses yang crash)
│       └── keepalive.py         # ColabKeepAliveDisplay + cleanup + SIGKILL kernel
└── tests/                       # Unit test tanpa membutuhkan GPU
    ├── test_core.py
    ├── test_gateway.py
    ├── test_runtime_config.py
    └── test_kilo_launcher.py
```

---

## Cara Menjalankan di Colab atau Kaggle

1. Buka `notebook/Kilo_AI_Server.ipynb` di Google Colab atau Kaggle, lalu aktifkan akselerator **GPU (disarankan T4)**.
2. Tambahkan secret yang kita butuhkan di menu **Colab Secrets** atau **Kaggle Add-ons → Secrets**:
   - `KILO_API_KEY` *(opsional)*: jika tidak diisi, notebook otomatis membuat API key URL-safe baru setiap sesi.
   - `NGROK_AUTHTOKEN` *(opsional)*: dipakai bila tunnel fallback ke **ngrok**.
   - `ZROK_TOKEN` *(opsional)*: dipakai bila tunnel fallback ke **zrok**.
   - `HF_TOKEN` *(opsional)*: diperlukan jika kita memakai model gated dari Hugging Face.
   - `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_TO` *(opsional)*: jika kita mengaktifkan `SEND_SHUTDOWN_EMAIL = True`.
3. Pada **Cell 0**, isi `REPO_BRANCH` sesuai branch yang ingin kita pakai (`dev`, `main`, atau `master`).
4. Jalankan seluruh cell secara berurutan dari atas ke bawah.
5. Salin **Public URL** dan **API Key** yang muncul di output Cell 2 dan Cell 5 untuk dipakai di laptop kita.

> **Catatan streaming**: Cloudflare Quick Tunnel tidak selalu menjamin dukungan penuh untuk *Server-Sent Events* (SSE). Bila streaming di laptop terasa terputus, kita bisa menambahkan secret `NGROK_AUTHTOKEN` atau `ZROK_TOKEN` lalu mengubah `TUNNEL_PRIORITY` (misalnya `ngrok,zrok,cloudflare`).

---

## Cara Menghubungkan dari Laptop Kita

### 1. Uji cepat dengan `curl`

```bash
curl -sS "https://<URL-TUNNEL>/v1/chat/completions"   -H "Authorization: Bearer <KILO_API_KEY>"   -H "Content-Type: application/json"   -d '{
    "model": "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ",
    "messages": [{"role": "user", "content": "Halo!"}]
  }'
```

### 2. Jalankan Kilo CLI / TUI lewat `client/local_relay_client.sh`

```bash
chmod +x client/local_relay_client.sh
KILO_BASE_URL="https://<URL-TUNNEL>" KILO_MODEL_ALIAS="Qwen/Qwen2.5-Coder-7B-Instruct-AWQ" ./client/local_relay_client.sh
```

Script ini akan meminta API key secara tersembunyi, memeriksa koneksi `/v1/models`, membuat konfigurasi sementara di direktori privat, lalu menghapusnya kembali saat sesi berakhir.

---

## Pengelolaan Branch & Pengembangan

Repository ini sudah dilengkapi workflow GitHub Actions (`.github/workflows/validation.yml`) yang memvalidasi branch `dev`, `main`, dan `master` secara otomatis. Kita bisa menjalankan pengujian lokal tanpa GPU dengan perintah:

```bash
python -m pip install -e ".[dev]"
pytest -q
bash -n client/local_relay_client.sh
```

### Ringkasan Alur Auto-Kill Runtimer

Saat batas waktu `KEEP_TUNNEL_ON_MIN` habis, `ColabKeepAliveDisplay` menjalankan urutan berikut:
1. Menghentikan `ServiceWatchdog` agar tidak ada proses yang dihidupkan ulang.
2. Menutup tunnel aktif (`cloudflared`, `ngrok`, atau `zrok`).
3. Menghentikan proses `vllm` dan gateway (`SIGTERM`, lalu `SIGKILL` jika masih bertahan).
4. Mengirim email laporan beserta potongan log *(bila `SEND_SHUTDOWN_EMAIL = True`)*.
5. Menjalankan `google.colab.runtime.unassign()` (di Colab), lalu mengirim **`SIGKILL`** ke PID kernel (`os.kill(os.getpid(), signal.SIGKILL)`) agar kuota GPU Colab/Kaggle langsung berhenti terpakai.
