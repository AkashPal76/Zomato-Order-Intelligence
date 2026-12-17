"""Build the image and exercise the running container: python -m scripts.partE_docker_check [fixtures.json] [port]"""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()

fixtures = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv)>1 else {}
port = sys.argv[2] if len(sys.argv)>2 else "8000"
subprocess.run(["docker","build","-t","zomato-check","."],check=True)
cid = docker("run","-d","-p","127.0.0.1::"+port,"zomato-check")
try:
    base = "http://" + docker("port",cid,port+"/tcp").splitlines()[0]
    def get(path, body=None):
        req = Request(base+path, data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=15) as reply:
            return json.load(reply)
    for attempt in range(90):
        try:
            health = get("/health")
            break
        except URLError:
            if docker("inspect","-f","{{.State.Running}}",cid)!="true":
                raise RuntimeError("Container exited")
            time.sleep(2)
    else:
        raise RuntimeError("Health endpoint unavailable")
    print("Health response",health)
    schema = get("/openapi.json")
    routes = [k for k,v in schema["paths"].items() if "post" in v]
    print("POST routes",routes)
    print(docker("exec",cid,"python","-c","import torch; print(torch.__version__); assert torch.version.cuda is None"))
    for path, payload in fixtures.items():
        if path not in routes:
            raise ValueError(path)
        result = get(path,payload)
        if not result:
            raise ValueError("Empty response")
        print(path,result)
    print("Untested POST routes", sorted(set(routes)-set(fixtures)))
finally:
    docker("rm","-f",cid)
