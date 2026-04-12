import time
from pycloudflared import try_cloudflare

print("Starting cloudflare tunnel for port 8000...")
tunnel = try_cloudflare(port=8000)
print(f"\n" + "="*50)
print(f"YOUR MOBILE TUNNEL URL IS:")
print(f"==> {tunnel.tunnel}")
print("="*50 + "\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
