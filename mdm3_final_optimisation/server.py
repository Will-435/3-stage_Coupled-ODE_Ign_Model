"""Local dashboard server: python server.py (no internet resources required)."""
import argparse
import json
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from engine import MODEL,predict
ROOT=Path(__file__).resolve().parent

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(ROOT/'static'),**kwargs)
    def send_json(self,status,data):
        body=json.dumps(data,allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if urlparse(self.path).path=='/api/meta':
            m={k:v for k,v in MODEL.items() if k not in ('training_features_si','logistic')}
            self.send_json(200,m)
        elif urlparse(self.path).path.startswith('/api/'):
            self.send_json(404,{'error':'Unknown endpoint'})
        else:super().do_GET()
    def do_POST(self):
        if self.path!='/api/predict':return self.send_json(404,{'error':'Unknown endpoint'})
        if self.headers.get('Origin') and urlparse(self.headers['Origin']).netloc!=self.headers.get('Host'):
            return self.send_json(403,{'error':'Cross-origin requests are not accepted'})
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=16384:raise ValueError('Request must contain a small JSON object')
            payload=json.loads(self.rfile.read(length))
            result=predict(payload)
        except (ValueError,TypeError,OverflowError) as e:return self.send_json(400,{'error':str(e)})
        except Exception:
            self.log_error('Prediction failed')
            return self.send_json(500,{'error':'Model computation failed. Check the server terminal.'})
        self.send_json(200,result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8000);args=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Open http://127.0.0.1:{args.port} — Ctrl+C to stop',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
