from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require("sim")

targets = [
    "/Dobot/Script",
    "/Dobot/suctionCup/Script",
    "/conveyor/Script",
]

for path in targets:
    print("=" * 60)
    print(f"ISI SKRIP: {path}")
    print("=" * 60)
    try:
        h = sim.getObject(path)
        try:
            code = sim.getStringProperty(h, "code")
        except Exception:
            code = sim.getScriptStringParam(h, sim.scriptstringparam_text)
        print(code)
    except Exception as e:
        print(f"Gagal membaca {path}: {e}")