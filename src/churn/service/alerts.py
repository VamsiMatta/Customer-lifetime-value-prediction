"""Alert delivery. Slack webhook and/or SMTP when configured through env vars; otherwise logs only."""
from __future__ import annotations
import json, logging, os, smtplib, urllib.request
from email.message import EmailMessage

log = logging.getLogger("churn.alerts")


def format_alert(records: list[dict], run: dict) -> str:
    lines = [f"Churn alert: {len(records)} priority customers (model {run.get('model_version')}, drift={run.get('drift', {}).get('triggered')})"]
    for r in records:
        why = "; ".join(f"{x['feature']}={x['value']} -> {x['action']}" for x in r.get("reasons", [])[:2]) or "n/a"
        lines.append(f"- {r.get('customer_id')}: P(churn)={r['p_cal']:.0%}, expected value ${r['expected_value']:.0f}. {why}")
    return "\n".join(lines)


def send_alerts(records: list[dict], run: dict) -> dict:
    if not records: return {"sent": False, "reason": "no targets"}
    text, sent = format_alert(records, run), []
    hook = os.getenv("SLACK_WEBHOOK_URL")
    if hook:
        try:
            req = urllib.request.Request(hook, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10); sent.append("slack")
        except Exception as e: log.warning("Slack failed: %s", e)
    host, to = os.getenv("SMTP_HOST"), os.getenv("ALERT_TO")
    if host and to and not sent:       # SMTP used as fallback when Slack is absent/failed
        try:
            m = EmailMessage(); m["Subject"] = "Churn alert"; m["From"] = os.getenv("SMTP_USER", "churn@localhost"); m["To"] = to; m.set_content(text)
            with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", 587))) as s:
                s.starttls(); 
                if os.getenv("SMTP_USER"): s.login(os.getenv("SMTP_USER"), os.getenv("SMTP_PASS", ""))
                s.send_message(m)
            sent.append("smtp")
        except Exception as e: log.warning("SMTP failed: %s", e)
    if not sent: log.info("ALERT (no channel configured):\n%s", text)
    return {"sent": bool(sent), "channels": sent}
