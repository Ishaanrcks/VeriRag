# Deploying VeriRAG to AWS (wake-on-demand EC2)

The live demo (`space/app.py`, the Gradio build) runs self-hosted on a single
EC2 instance rather than a managed PaaS, with a Lambda-fronted wake-up so the
instance isn't billed 24/7 for a portfolio demo that gets occasional traffic.

## Architecture

```mermaid
flowchart LR
    V["Visitor"] --> L["Lambda Function URL<br/>(public, no auth)"]
    L -->|ec2.start_instances| E["EC2 instance<br/>(stopped when idle)"]
    L -->|HTML + 5s meta-refresh| V
    E -->|systemd on boot| S["verirag.service<br/>Gradio app, port 7860"]
    E -->|cron, every 5 min| D["DuckDNS<br/>dynamic DNS record"]
    V -.->|redirected here| D
    D --> S
```

1. A visitor opens the public **Lambda Function URL**. The function calls
   `ec2.start_instances` (safe to call on an already-running instance) and
   returns a small HTML page with a `<meta http-equiv="refresh">` redirect to
   the app's DuckDNS hostname.
2. EC2 boots; `systemd` starts `verirag.service`, which runs `space/app.py`
   (the Gradio build — see [deploy_hf_spaces.md](deploy_hf_spaces.md) for the
   same build's HF Spaces packaging) bound to `0.0.0.0:7860`.
3. A cron job on the instance pings DuckDNS every 5 minutes so the dynamic DNS
   record tracks the instance's public IP across stop/start cycles (EC2
   normally reassigns a new public IP each time an instance starts, unless an
   Elastic IP is attached).
4. The browser's redirect lands on the DuckDNS hostname once the app is up.

## Lambda function

Minimal handler — `ec2.start_instances`, then return the redirect page:

```python
import boto3

ec2 = boto3.client("ec2", region_name="<your-region>")
INSTANCE_ID = "<your-instance-id>"
APP_URL = "http://<your-duckdns-host>:7860"

def lambda_handler(event, context):
    try:
        ec2.start_instances(InstanceIds=[INSTANCE_ID])
    except Exception as e:
        print(f"Error starting instance: {e}")

    html = f"""<!DOCTYPE html><html><head>
    <title>VeriRAG is waking up...</title>
    <meta http-equiv="refresh" content="5;url={APP_URL}">
    </head><body>
    <p>The server is booting up. Redirecting in 5 seconds...</p>
    </body></html>"""
    return {"statusCode": 200, "headers": {"Content-Type": "text/html"}, "body": html}
```

The function's execution role needs `ec2:StartInstances` scoped to that one
instance ARN — nothing broader. The Function URL is set to `AUTH_TYPE: NONE`
(public invoke) since it's meant to be hit directly by a browser; there's no
state-changing action behind it beyond "start this one box."

## EC2 side

* `systemd` unit (`verirag.service`) runs `python space/app.py` (or the
  Gradio entry point) on boot, listening on `0.0.0.0:7860`.
* A `crontab` entry every 5 minutes calls the DuckDNS update URL with that
  domain's token, so the DNS record follows the instance's current public IP.
* Inbound security group: 22 (SSH, restricted to a known IP) and 7860
  (Gradio, open — this is a public demo).

## Known gaps

Documented rather than silently worked around, matching how the rest of this
project reports limitations:

- **Cold-boot race condition.** The Lambda page redirects on a fixed 5-second
  timer, not a readiness check, so a cold start (instance was stopped) can
  redirect before Gradio has finished loading models, giving the visitor a
  connection-refused page until they refresh ~30–60s later. The fix is a
  readiness poll — either the Lambda page polling port 7860 client-side
  before redirecting, or the Lambda itself checking before returning — not
  yet built.
- **Auto-shutdown is a fixed timer, not idle detection.** `verirag.service`
  shuts the instance down 1 hour after it starts (`ExecStartPost=+sleep 3600
  && shutdown -h now`), regardless of whether anyone's using it. This caps
  worst-case billing from a forgotten tab or a bot crawling the public URL,
  but it will also kill an active session right at the 1-hour mark. True
  idle detection (last-request timestamp, stop after N idle minutes) is
  still open.
- **HTTP only, no TLS.** The app is served over plain `http://` on port 7860.
  Terminating TLS (Nginx or Caddy in front of the Gradio port, with
  Let's Encrypt) is still open.
- **No DeepSeek balance monitoring.** If the backend account runs out of
  funds, demo corpus ingestion now stops early and surfaces a warning in the
  corpus sidebar instead of silently degrading through every remaining
  file's chunks (see `llm/client.py`'s `insufficient_balance_detected`), but
  nothing pages anyone when it happens — the first signal is still a
  visitor seeing the warning or a query failing. A balance check in the
  wake-up Lambda, or a scheduled alert, is still open.
